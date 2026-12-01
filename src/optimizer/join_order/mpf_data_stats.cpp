#include "duckdb/optimizer/join_order/mpf_data_stats.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/algorithm.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/optimizer/join_order/mpf_plan_enumerator.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>

namespace duckdb {

static constexpr idx_t MPF_NO_RELATION = DConstants::INVALID_INDEX;
//! A variable's values index arrays: at most this many per row of the tables, plus a margin
static constexpr idx_t MPF_VALUES_PER_ROW = 16;
static constexpr idx_t MPF_VALUES_MARGIN = idx_t(1) << 20;
static constexpr idx_t MPF_MAX_DOMAIN = idx_t(1) << 30;
//! Elements that the per-table part touches per row (FULL): the scan (2), the degree
//! vectors (2), the indexes on both columns (2 + 2) and the distinct pairs (1)
static constexpr double MPF_TABLE_ELEMENTS_PER_ROW = 9;

using MPFStatsClock = std::chrono::steady_clock;

static double MPFMsSince(MPFStatsClock::time_point begin) {
	return std::chrono::duration<double, std::milli>(MPFStatsClock::now() - begin).count();
}

static mpf_set_t MPFBit(idx_t index) {
	return mpf_set_t(1) << index;
}

static idx_t MPFCount(mpf_set_t set) {
	idx_t count = 0;
	for (; set; set &= set - 1) {
		count++;
	}
	return count;
}

static idx_t MPFLowest(mpf_set_t set) {
	return idx_t(__builtin_ctzll(set));
}

//! The distinct tuples of n rows drawn evenly from `combinations` values
static double MPFDraws(double combinations, double rows) {
	const auto per_value = rows / combinations;
	if (!(per_value > 1e-9)) {
		return rows;
	}
	return combinations * -std::expm1(-per_value);
}

//===--------------------------------------------------------------------===//
// Options
//===--------------------------------------------------------------------===//
static constexpr const char *MPF_STATS_LEVEL_NAMES[] = {"off", "pairs", "full", "auto"};

MPFStatsLevel MPFStatsOptions::ParseLevel(const string &text) {
	auto name = StringUtil::Lower(text);
	StringUtil::Trim(name);
	for (idx_t i = 0; i < 4; i++) {
		if (name == MPF_STATS_LEVEL_NAMES[i]) {
			return MPFStatsLevel(i);
		}
	}
	throw InvalidInputException("mpf_stats must be 'off', 'pairs', 'full' or 'auto' (got '%s')", text);
}

const char *MPFStatsOptions::LevelName(MPFStatsLevel level) {
	return MPF_STATS_LEVEL_NAMES[idx_t(level)];
}

void MPFStatsOptions::ParseOptions(const string &text, MPFStatsOptions &options) {
	for (auto &item : StringUtil::Split(text, ',')) {
		auto entry = item;
		StringUtil::Trim(entry);
		if (entry.empty()) {
			continue;
		}
		const auto equals = entry.find('=');
		if (equals == string::npos) {
			throw InvalidInputException("mpf_stats_options: expected name=value, got '%s'", entry);
		}
		auto name = StringUtil::Lower(entry.substr(0, equals));
		auto value_text = entry.substr(equals + 1);
		StringUtil::Trim(name);
		StringUtil::Trim(value_text);
		errno = 0;
		char *end = nullptr;
		const auto value = std::strtod(value_text.c_str(), &end);
		if (value_text.empty() || *end != '\0' || errno != 0 || !std::isfinite(value) || value < 0) {
			throw InvalidInputException("mpf_stats_options: %s must be a number >= 0, got '%s'", name, value_text);
		}
		auto count = [&](double minimum) {
			if (value != std::floor(value) || value < minimum || value > 9e15) {
				throw InvalidInputException("mpf_stats_options: %s must be a whole number >= %g, got '%s'", name,
				                            minimum, value_text);
			}
			return idx_t(value);
		};
		if (name == "sample") {
			options.sample = count(0);
		} else if (name == "heavy") {
			options.heavy = count(0);
		} else if (name == "budget") {
			options.budget = count(1);
		} else if (name == "seed") {
			options.seed = count(0);
		} else if (name == "gate") {
			options.gate = value;
		} else if (name == "ns") {
			if (value <= 0) {
				throw InvalidInputException("mpf_stats_options: ns must be more than 0, got '%s'", value_text);
			}
			options.ns = value;
		} else {
			throw InvalidInputException(
			    "mpf_stats_options: unknown option '%s' (sample, heavy, budget, gate, ns, seed)", name);
		}
	}
}

string MPFStatsOptions::ToString() const {
	return StringUtil::Format("sample %llu, heavy %llu, budget %llu, gate %g, ns %g, seed %llu", sample, heavy, budget,
	                          gate, ns, seed);
}

MPFStatsOptions MPFStatsOptions::Get(ClientContext &context) {
	MPFStatsOptions options;
	Value value;
	if (context.TryGetCurrentSetting("mpf_stats", value) && !value.IsNull()) {
		options.level = ParseLevel(value.ToString());
	}
	if (context.TryGetCurrentSetting("mpf_stats_options", value) && !value.IsNull()) {
		ParseOptions(value.ToString(), options);
	}
	return options;
}

//===--------------------------------------------------------------------===//
// The chain
//===--------------------------------------------------------------------===//
//! The relations in chain order and the variables between them, from the end with the
//! lower variable index; false and `reason` unless the query is a chain of tables
static bool MPFChainOrder(const MPFQuery &query, vector<idx_t> &rel_at, vector<idx_t> &var_at, string &reason) {
	const auto relation_count = query.relations.size();
	if (relation_count < 2) {
		reason = "one relation";
		return false;
	}
	vector<idx_t> uses(query.variables.size(), 0);
	for (idx_t r = 0; r < relation_count; r++) {
		auto &relation = query.relations[r];
		if (relation.variables.size() != 2) {
			reason = relation.name + " has " + to_string(relation.variables.size()) + " variables, not 2";
			return false;
		}
		if (!relation.table) {
			reason = relation.name + " is not a table without filters";
			return false;
		}
		if (query.has_hints && relation.unique_keys.empty()) {
			reason = relation.name + " has row numbers (no key in mpf_hints)";
			return false;
		}
		for (auto &variable : relation.variables) {
			for (auto &column : query.variables[variable].columns) {
				if (column.relation_id == r && column.type != LogicalType::INTEGER) {
					reason = relation.name + "." + column.name + " is not an INTEGER";
					return false;
				}
			}
			uses[variable]++;
		}
	}
	vector<idx_t> ends;
	for (idx_t v = 0; v < uses.size(); v++) {
		if (uses[v] > 2) {
			reason = "v" + to_string(v) + " joins " + to_string(uses[v]) + " relations";
			return false;
		}
		if (uses[v] == 1) {
			ends.push_back(v);
		}
	}
	// The relations are edges between their two variables, connected (no cross product),
	// with at most two at a variable: a path, unless there is no end (a cycle)
	if (ends.size() != 2) {
		reason = "a cycle";
		return false;
	}
	for (idx_t v = 0; v < uses.size(); v++) {
		if (query.variables[v].is_query_variable && uses[v] != 1) {
			reason = "GROUP BY v" + to_string(v) + ", which is inside the chain";
			return false;
		}
	}
	rel_at.clear();
	var_at.assign(1, ends[0]);
	vector<bool> used(relation_count, false);
	while (rel_at.size() < relation_count) {
		const auto variable = var_at.back();
		idx_t next = MPF_NO_RELATION;
		for (idx_t r = 0; r < relation_count; r++) {
			auto &vars = query.relations[r].variables;
			if (!used[r] && (vars[0] == variable || vars[1] == variable)) {
				next = r;
				break;
			}
		}
		if (next == MPF_NO_RELATION) {
			reason = "not one chain";
			return false;
		}
		used[next] = true;
		rel_at.push_back(next);
		auto &vars = query.relations[next].variables;
		var_at.push_back(vars[0] == variable ? vars[1] : vars[0]);
	}
	return true;
}

bool MPFDataStats::IsChain(const MPFQuery &query, string &reason) {
	vector<idx_t> rel_at, var_at;
	return MPFChainOrder(query, rel_at, var_at, reason);
}

void MPFDataStats::PredictElements(const MPFQuery &query, const MPFStatsOptions &options, double &table,
                                   double &query_part) {
	vector<idx_t> rel_at, var_at;
	string reason;
	table = query_part = 0;
	if (!MPFChainOrder(query, rel_at, var_at, reason)) {
		return;
	}
	const auto n = rel_at.size();
	for (idx_t p = 0; p < n; p++) {
		table += MPF_TABLE_ELEMENTS_PER_ROW * query.relations[rel_at[p]].cardinality;
	}
	// A pass over an end table per marginal of a piece, and one sample per piece
	for (idx_t lo = 0; lo < n; lo++) {
		for (idx_t hi = lo + 1; hi < n; hi++) {
			query_part += query.relations[rel_at[lo]].cardinality + query.relations[rel_at[hi]].cardinality +
			              double(options.budget);
		}
	}
}

MPFDataStats::MPFDataStats(const MPFQuery &query, MPFStatsLevel level, const MPFStatsOptions &options)
    : level(level), options(options), relation_count(query.relations.size()), random(int64_t(options.seed)) {
	query_variable_set = MPFBit(query.variables.size()) - 1;
	string reason;
	if (!MPFChainOrder(query, rel_at, var_at, reason)) {
		throw InternalException("MPF statistics of a query that is not a chain: %s", reason);
	}
	position.resize(relation_count);
	for (idx_t p = 0; p < relation_count; p++) {
		position[rel_at[p]] = p;
	}
	for (auto &relation : query.relations) {
		relation_variables.push_back({relation.variables[0], relation.variables[1]});
	}
	columns.resize(relation_count);
	rows.assign(relation_count, 0);
	domain.assign(query.variables.size(), 1);
	degrees.resize(relation_count);
	base_values.assign(relation_count, {-1.0, -1.0});
	base_distinct.assign(relation_count, -1.0);
	indexes.resize(relation_count);
	marks.resize(query.variables.size());
}

unique_ptr<MPFDataStats> MPFDataStats::TryLoad(ClientContext &context, const MPFQuery &query, MPFStatsLevel level,
                                               const MPFStatsOptions &options, string &reason) {
	D_ASSERT(level == MPFStatsLevel::PAIRS || level == MPFStatsLevel::FULL);
	if (!IsChain(query, reason)) {
		return nullptr;
	}
	auto result = unique_ptr<MPFDataStats>(new MPFDataStats(query, level, options));
	auto &stats = *result;
	const auto scan_begin = MPFStatsClock::now();
	const vector<LogicalType> types {LogicalType::INTEGER, LogicalType::INTEGER};
	for (idx_t r = 0; r < stats.relation_count; r++) {
		auto &relation = query.relations[r];
		// A copy of the pointer: the query is const, the table is read
		auto table_entry = relation.table;
		auto &table = table_entry->Cast<DuckTableEntry>();
		auto &storage = table.GetStorage();
		auto &transaction = DuckTransaction::Get(context, table.catalog);
		vector<StorageIndex> storage_ids;
		for (auto &column : relation.table_columns) {
			storage_ids.push_back(table.GetStorageIndex(column));
		}
		// The rows that the query sees: committed, and those of this transaction
		TableScanState state;
		storage.InitializeScan(context, transaction, state, storage_ids);
		DataChunk chunk;
		chunk.Initialize(context, types);
		auto &relation_columns = stats.columns[r];
		for (auto &column : relation_columns) {
			column.reserve(storage.GetTotalRows());
		}
		while (true) {
			chunk.Reset();
			storage.Scan(transaction, chunk, state);
			const auto count = chunk.size();
			if (count == 0) {
				break;
			}
			for (idx_t k = 0; k < 2; k++) {
				UnifiedVectorFormat format;
				chunk.data[k].ToUnifiedFormat(count, format);
				auto data = UnifiedVectorFormat::GetData<int32_t>(format);
				auto &column = relation_columns[k];
				for (idx_t i = 0; i < count; i++) {
					const auto index = format.sel->get_index(i);
					if (!format.validity.RowIsValid(index)) {
						reason = "a NULL key in " + relation.name;
						return nullptr;
					}
					if (data[index] < 0) {
						reason = "a negative key in " + relation.name;
						return nullptr;
					}
					column.push_back(data[index]);
				}
			}
		}
		stats.rows[r] = relation_columns[0].size();
	}
	stats.scan_ms = MPFMsSince(scan_begin);

	idx_t total_rows = 0;
	for (idx_t r = 0; r < stats.relation_count; r++) {
		total_rows += stats.rows[r];
		for (idx_t k = 0; k < 2; k++) {
			auto &column = stats.columns[r][k];
			const auto variable = stats.relation_variables[r][k];
			if (!column.empty()) {
				const auto largest = idx_t(*std::max_element(column.begin(), column.end()));
				stats.domain[variable] = MaxValue(stats.domain[variable], largest + 1);
			}
		}
	}
	const auto limit = MinValue(MPF_VALUES_PER_ROW * total_rows + MPF_VALUES_MARGIN, MPF_MAX_DOMAIN);
	for (idx_t v = 0; v < stats.domain.size(); v++) {
		if (stats.domain[v] > limit) {
			reason = StringUtil::Format("keys of v%llu up to %llu for %llu rows, too sparse for arrays", v,
			                            stats.domain[v] - 1, total_rows);
			return nullptr;
		}
	}
	// The per-table part: what the estimates of any plan start from
	for (idx_t r = 0; r < stats.relation_count; r++) {
		for (auto variable : stats.relation_variables[r]) {
			stats.BaseValues(r, variable);
		}
		stats.BaseDistinct(r);
	}
	return result;
}

idx_t MPFDataStats::Slot(idx_t relation, idx_t variable) const {
	D_ASSERT(relation_variables[relation][0] == variable || relation_variables[relation][1] == variable);
	return relation_variables[relation][0] == variable ? 0 : 1;
}

void MPFDataStats::ToPiece(mpf_set_t relations, idx_t &lo, idx_t &hi) const {
	lo = relation_count;
	hi = 0;
	idx_t count = 0;
	for (auto set = relations; set; set &= set - 1) {
		const auto p = position[MPFLowest(set)];
		lo = MinValue(lo, p);
		hi = MaxValue(hi, p);
		count++;
	}
	if (count == 0 || count != hi - lo + 1) {
		throw InternalException("MPF statistics: the relations of a node are not a piece of the chain");
	}
}

idx_t MPFDataStats::BaseRelation(const MPFPlanNode &node) const {
	reference<const MPFPlanNode> current = node;
	while (current.get().type == MPFPlanNodeType::PROJECT || current.get().type == MPFPlanNodeType::OMITTED_AGGREGATE) {
		current = *current.get().left;
	}
	return current.get().type == MPFPlanNodeType::SCAN ? MPFLowest(current.get().relations) : MPF_NO_RELATION;
}

//===--------------------------------------------------------------------===//
// Per table
//===--------------------------------------------------------------------===//
const vector<double> &MPFDataStats::Degrees(idx_t relation, idx_t variable) {
	const auto slot = Slot(relation, variable);
	auto &result = degrees[relation][slot];
	if (result.empty()) {
		const auto begin = MPFStatsClock::now();
		result.assign(domain[variable], 0.0);
		for (auto value : columns[relation][slot]) {
			result[value] += 1;
		}
		table_elements += double(rows[relation]);
		table_ms += MPFMsSince(begin);
	}
	return result;
}

double MPFDataStats::BaseValues(idx_t relation, idx_t variable) {
	auto &result = base_values[relation][Slot(relation, variable)];
	if (result < 0) {
		auto &counts = Degrees(relation, variable);
		const auto begin = MPFStatsClock::now();
		result = double(std::count_if(counts.begin(), counts.end(), [](double c) { return c > 0; }));
		table_ms += MPFMsSince(begin);
	}
	return result;
}

const MPFDataStats::Index &MPFDataStats::GetIndex(idx_t relation, idx_t variable) {
	const auto slot = Slot(relation, variable);
	auto &result = indexes[relation][slot];
	if (!result) {
		auto &counts = Degrees(relation, variable);
		const auto begin = MPFStatsClock::now();
		auto index = make_uniq<Index>();
		index->offsets.assign(domain[variable] + 1, 0);
		for (idx_t x = 0; x < domain[variable]; x++) {
			index->offsets[x + 1] = index->offsets[x] + idx_t(counts[x]);
		}
		// In the order of the rows, as a stable sort
		auto &keys = columns[relation][slot];
		auto &others = columns[relation][1 - slot];
		index->other.resize(keys.size());
		vector<idx_t> fill(index->offsets.begin(), index->offsets.end() - 1);
		for (idx_t i = 0; i < keys.size(); i++) {
			index->other[fill[keys[i]]++] = others[i];
		}
		result = std::move(index);
		table_elements += 2 * double(rows[relation]);
		table_ms += MPFMsSince(begin);
	}
	return *result;
}

vector<uint32_t> &MPFDataStats::Marks(idx_t variable) {
	auto &result = marks[variable];
	if (result.empty()) {
		result.assign(domain[variable], 0);
	}
	return result;
}

uint32_t MPFDataStats::NextMark() {
	if (++mark == 0) {
		for (auto &values : marks) {
			std::fill(values.begin(), values.end(), 0);
		}
		mark = 1;
	}
	return mark;
}

double MPFDataStats::BaseDistinct(idx_t relation) {
	auto &result = base_distinct[relation];
	if (result < 0) {
		auto &index = GetIndex(relation, relation_variables[relation][0]);
		const auto other = relation_variables[relation][1];
		auto &seen = Marks(other);
		const auto begin = MPFStatsClock::now();
		double count = 0;
		for (idx_t x = 0; x + 1 < index.offsets.size(); x++) {
			const auto generation = NextMark();
			for (auto i = index.offsets[x]; i < index.offsets[x + 1]; i++) {
				const auto y = index.other[i];
				if (seen[y] != generation) {
					seen[y] = generation;
					count++;
				}
			}
		}
		result = count;
		table_elements += double(rows[relation]);
		table_ms += MPFMsSince(begin);
	}
	return result;
}

//===--------------------------------------------------------------------===//
// Paths
//===--------------------------------------------------------------------===//
const vector<double> &MPFDataStats::Marginal(idx_t lo, idx_t hi, idx_t side) {
	if (lo == hi) {
		return Degrees(rel_at[lo], var_at[lo + side]);
	}
	const auto key = (lo * relation_count + hi) * 2 + side;
	auto entry = marginals.find(key);
	if (entry != marginals.end()) {
		return entry->second;
	}
	// The piece without its end table, then one pass over that table. References to the
	// elements of an unordered_map stay valid when it grows.
	idx_t table, end, link;
	const vector<double> *rest;
	if (side == 0) {
		table = rel_at[lo];
		end = var_at[lo];
		link = var_at[lo + 1];
		rest = &Marginal(lo + 1, hi, 0);
	} else {
		table = rel_at[hi];
		end = var_at[hi + 1];
		link = var_at[hi];
		rest = &Marginal(lo, hi - 1, 1);
	}
	const auto begin = MPFStatsClock::now();
	vector<double> result(domain[end], 0.0);
	auto &ends = columns[table][Slot(table, end)];
	auto &links = columns[table][Slot(table, link)];
	for (idx_t i = 0; i < ends.size(); i++) {
		result[ends[i]] += (*rest)[links[i]];
	}
	paths_elements += double(rows[table]);
	paths_ms += MPFMsSince(begin);
	return marginals.emplace(key, std::move(result)).first->second;
}

double MPFDataStats::Paths(idx_t lo, idx_t hi) {
	const auto key = lo * relation_count + hi;
	auto entry = piece_paths.find(key);
	if (entry != piece_paths.end()) {
		return entry->second;
	}
	// From the end with the lower variable index, as planstats.py
	auto &counts = Marginal(lo, hi, var_at[lo] < var_at[hi + 1] ? 0 : 1);
	double result = 0;
	for (auto count : counts) {
		result += count;
	}
	piece_paths[key] = result;
	return result;
}

double MPFDataStats::Values(idx_t lo, idx_t hi, idx_t variable) {
	const auto key = (lo * relation_count + hi) * domain.size() + variable;
	auto entry = values.find(key);
	if (entry != values.end()) {
		return entry->second;
	}
	auto positive = [](double count) {
		return count > 0;
	};
	double result;
	if (variable == var_at[lo] || variable == var_at[hi + 1]) {
		auto &counts = Marginal(lo, hi, variable == var_at[lo] ? 0 : 1);
		result = double(std::count_if(counts.begin(), counts.end(), positive));
	} else {
		// An inner variable: a value with paths on both sides
		idx_t p = lo + 1;
		while (p <= hi && var_at[p] != variable) {
			p++;
		}
		if (p > hi) {
			throw InternalException("MPF statistics: v%llu is not in the piece", variable);
		}
		auto &left = Marginal(lo, p - 1, 1);
		auto &right = Marginal(p, hi, 0);
		result = 0;
		for (idx_t x = 0; x < left.size(); x++) {
			if (left[x] > 0 && right[x] > 0) {
				result++;
			}
		}
	}
	values[key] = result;
	return result;
}

double MPFDataStats::Support(mpf_set_t relations, mpf_set_t variables) {
	variables &= query_variable_set;
	const auto key = make_pair(relations, variables);
	auto entry = supports.find(key);
	if (entry != supports.end()) {
		return entry->second;
	}
	idx_t lo, hi;
	ToPiece(relations, lo, hi);
	const auto ends = MPFBit(var_at[lo]) | MPFBit(var_at[hi + 1]);
	double result;
	if (!variables) {
		result = 1;
	} else if (MPFCount(variables) == 1) {
		result = Values(lo, hi, MPFLowest(variables));
	} else if (variables == ends && lo == hi) {
		result = BaseDistinct(rel_at[lo]);
	} else if (variables == ends) {
		result = Sampled(lo, hi, MinValue(var_at[lo], var_at[hi + 1]), MaxValue(var_at[lo], var_at[hi + 1]));
	} else {
		// Not the two ends (no MatMul or aggregate of a chain has such groups): as if the
		// paths were drawn evenly from the combinations of the values
		double combinations = 1;
		for (auto set = variables; set; set &= set - 1) {
			combinations *= Values(lo, hi, MPFLowest(set));
		}
		result = MinValue(MPFDraws(combinations, Paths(lo, hi)), Paths(lo, hi));
	}
	supports[key] = result;
	return result;
}

bool MPFDataStats::Expand(const vector<Step> &steps, int32_t start, int64_t cap, int64_t &used, idx_t &step,
                          vector<int32_t> &front, vector<int32_t> &next) {
	front.assign(1, start);
	used = 0;
	for (step = 0; step < steps.size(); step++) {
		auto &index = *steps[step].index;
		int64_t size = 0;
		for (auto x : front) {
			size += int64_t(index.offsets[x + 1] - index.offsets[x]);
		}
		if (used + size > cap) {
			return false;
		}
		used += size;
		auto &seen = Marks(steps[step].out);
		const auto generation = NextMark();
		next.clear();
		for (auto x : front) {
			for (auto i = index.offsets[x]; i < index.offsets[x + 1]; i++) {
				const auto y = index.other[i];
				if (seen[y] != generation) {
					seen[y] = generation;
					next.push_back(y);
				}
			}
		}
		std::swap(front, next);
	}
	return true;
}

double MPFDataStats::Sampled(idx_t lo, idx_t hi, idx_t first, idx_t last) {
	sampled_pieces++;
	// The walk from `first` to `last`, with the paths from each value of a step's variable
	// in to the end (marginals shared with the other estimates) and its index
	vector<Step> steps;
	const bool forward = var_at[lo] == first;
	for (idx_t t = 0; t <= hi - lo; t++) {
		Step step;
		if (forward) {
			const auto p = lo + t;
			step.relation = rel_at[p];
			step.in = var_at[p];
			step.out = var_at[p + 1];
			step.paths_to_end = &Marginal(p, hi, 0);
		} else {
			const auto p = hi - t;
			step.relation = rel_at[p];
			step.in = var_at[p + 1];
			step.out = var_at[p];
			step.paths_to_end = &Marginal(lo, p, 1);
		}
		step.index = &GetIndex(step.relation, step.in);
		steps.push_back(step);
	}
	const auto last_values = Values(lo, hi, last);
	auto &first_paths = *steps[0].paths_to_end;

	const auto begin = MPFStatsClock::now();
	vector<int32_t> starts;
	for (idx_t x = 0; x < first_paths.size(); x++) {
		if (first_paths[x] > 0) {
			starts.push_back(int32_t(x));
		}
	}
	// The rows with the most paths (ties: the lower value), and the others in order
	vector<int32_t> heavy, rest;
	if (starts.size() > options.sample + options.heavy) {
		heavy = starts;
		std::partial_sort(heavy.begin(), heavy.begin() + int64_t(options.heavy), heavy.end(),
		                  [&](int32_t a, int32_t b) {
			                  return first_paths[a] != first_paths[b] ? first_paths[a] > first_paths[b] : a < b;
		                  });
		heavy.resize(options.heavy);
		auto sorted_heavy = heavy;
		std::sort(sorted_heavy.begin(), sorted_heavy.end());
		std::set_difference(starts.begin(), starts.end(), sorted_heavy.begin(), sorted_heavy.end(),
		                    std::back_inserter(rest));
	} else {
		heavy = starts;
	}
	// Balls into bins: the distinct ends of that many paths
	auto balls = [&](double paths) {
		return last_values > 0 ? last_values * -std::expm1(-paths / last_values) : 0.0;
	};
	const auto budget = int64_t(options.budget);
	int64_t left = budget;
	double total = 0;
	vector<int32_t> front, next;
	int64_t used;
	idx_t step;
	// Each heavy row has an equal share of a quarter of the budget when there are others;
	// beyond it, balls into bins on the paths left from where it stopped
	const auto heavy_cap = MaxValue<int64_t>(budget / int64_t(4 * MaxValue<idx_t>(heavy.size(), 1)), 1);
	for (auto start : heavy) {
		const auto complete = Expand(steps, start, rest.empty() ? left : heavy_cap, used, step, front, next);
		left -= used;
		if (complete) {
			total += double(front.size());
		} else {
			auto &paths = *steps[step].paths_to_end;
			double paths_left = 0;
			for (auto x : front) {
				paths_left += paths[x];
			}
			total += balls(paths_left);
		}
	}
	// The others in random order, exact, until the budget is used; scaled by the rows done
	if (!rest.empty()) {
		const auto draws = MinValue<idx_t>(options.sample, rest.size());
		idx_t done = 0;
		double found = 0;
		for (idx_t i = 0; i < draws; i++) {
			const auto j = i + idx_t(random.NextRandomInteger64() % uint64_t(rest.size() - i));
			std::swap(rest[i], rest[j]);
			const auto complete = Expand(steps, rest[i], left, used, step, front, next);
			left -= used;
			if (!complete) {
				break;
			}
			done++;
			found += double(front.size());
		}
		if (done) {
			total += found / double(done) * double(rest.size());
		} else {
			// Not one row fits: balls into bins per row on its paths
			for (auto start : rest) {
				total += balls(first_paths[start]);
			}
		}
	}
	sample_elements += double(budget - left);
	sample_ms += MPFMsSince(begin);
	return total;
}

//===--------------------------------------------------------------------===//
// PAIRS
//===--------------------------------------------------------------------===//
double MPFDataStats::ValuesInNode(const MPFPlanNode &node, idx_t variable) {
	double result = -1;
	for (auto set = node.relations; set; set &= set - 1) {
		const auto relation = MPFLowest(set);
		auto &vars = relation_variables[relation];
		if (vars[0] == variable || vars[1] == variable) {
			const auto count = BaseValues(relation, variable);
			result = result < 0 ? count : MinValue(result, count);
		}
	}
	return result < 0 ? node.rows : result;
}

double MPFDataStats::DistinctPairs(const MPFPlanNode &node, mpf_set_t variables) {
	const auto base = BaseRelation(node);
	if (base != MPF_NO_RELATION &&
	    variables == (MPFBit(relation_variables[base][0]) | MPFBit(relation_variables[base][1]))) {
		return BaseDistinct(base);
	}
	double combinations = 1;
	for (auto set = variables; set; set &= set - 1) {
		combinations *= ValuesInNode(node, MPFLowest(set));
	}
	return MinValue(node.rows, MPFDraws(combinations, node.rows));
}

//===--------------------------------------------------------------------===//
// Estimates of plan nodes
//===--------------------------------------------------------------------===//
double MPFDataStats::Rows(const MPFPlanNode &node) {
	double result = 1;
	switch (node.type) {
	case MPFPlanNodeType::SCAN:
		result = double(rows[MPFLowest(node.relations)]);
		break;
	case MPFPlanNodeType::PROJECT:
	case MPFPlanNodeType::OMITTED_AGGREGATE:
		result = node.left->rows;
		break;
	case MPFPlanNodeType::JOIN: {
		auto &left = *node.left;
		auto &right = *node.right;
		if (level == MPFStatsLevel::FULL) {
			// The children's rows times the exact selectivity of the join on the paths
			idx_t lo, hi, left_lo, left_hi, right_lo, right_hi;
			ToPiece(node.relations, lo, hi);
			ToPiece(left.relations, left_lo, left_hi);
			ToPiece(right.relations, right_lo, right_hi);
			const auto left_paths = Paths(left_lo, left_hi);
			const auto right_paths = Paths(right_lo, right_hi);
			result = left_paths > 0 && right_paths > 0
			             ? left.rows * right.rows * Paths(lo, hi) / (left_paths * right_paths)
			             : 0;
			break;
		}
		const auto join_variables = left.output_variables & right.output_variables & query_variable_set;
		const auto left_base = BaseRelation(left);
		const auto right_base = BaseRelation(right);
		if (left_base != MPF_NO_RELATION && right_base != MPF_NO_RELATION && MPFCount(join_variables) == 1) {
			// Two tables: exact, the sum over the values of the product of the degrees
			const auto variable = MPFLowest(join_variables);
			auto &left_degrees = Degrees(left_base, variable);
			auto &right_degrees = Degrees(right_base, variable);
			result = 0;
			for (idx_t x = 0; x < left_degrees.size(); x++) {
				result += left_degrees[x] * right_degrees[x];
			}
			break;
		}
		result = left.rows * right.rows;
		for (auto set = join_variables; set; set &= set - 1) {
			const auto variable = MPFLowest(set);
			result /= MaxValue(MaxValue(ValuesInNode(left, variable), ValuesInNode(right, variable)), 1.0);
		}
		break;
	}
	case MPFPlanNodeType::AGGREGATE:
		result = level == MPFStatsLevel::FULL ? Support(node.relations, node.output_variables)
		                                      : DistinctPairs(*node.left, node.output_variables & query_variable_set);
		break;
	}
	return MaxValue<double>(result, 1);
}

double MPFDataStats::Distinct(const MPFPlanNode &node, mpf_set_t variables) {
	variables &= query_variable_set;
	if (node.type == MPFPlanNodeType::AGGREGATE && variables == (node.output_variables & query_variable_set)) {
		return node.rows;
	}
	const auto result =
	    level == MPFStatsLevel::FULL ? Support(node.relations, variables) : DistinctPairs(node, variables);
	return MinValue(result, node.rows);
}

double MPFDataStats::Cells(const MPFPlanNode &matmul) {
	D_ASSERT(matmul.is_matmul);
	auto &left = *matmul.left->left;
	auto &right = *matmul.left->right;
	const auto row = MPFLowest(matmul.output_variables & left.output_variables);
	const auto column = MPFLowest(matmul.output_variables & right.output_variables);
	if (level != MPFStatsLevel::FULL) {
		return ValuesInNode(left, row) * ValuesInNode(right, column);
	}
	idx_t left_lo, left_hi, right_lo, right_hi;
	ToPiece(left.relations, left_lo, left_hi);
	ToPiece(right.relations, right_lo, right_hi);
	return Values(left_lo, left_hi, row) * Values(right_lo, right_hi, column);
}

string MPFDataStats::ToString(const vector<string> &relation_labels) const {
	string chain;
	for (idx_t p = 0; p < relation_count; p++) {
		chain += (p ? " v" : "v") + to_string(var_at[p]) + " " + relation_labels[rel_at[p]];
	}
	chain += " v" + to_string(var_at[relation_count]);
	string result = "[mpf] data statistics: " + string(MPFStatsOptions::LevelName(level)) + " (" + options.ToString() +
	                "), chain " + chain;
	for (idx_t r = 0; r < relation_count; r++) {
		result += StringUtil::Format("\n[mpf] data of %s: rows %llu, v%llu %.17g values, v%llu %.17g values, "
		                             "distinct pairs %.17g",
		                             relation_labels[r], rows[r], relation_variables[r][0], base_values[r][0],
		                             relation_variables[r][1], base_values[r][1], base_distinct[r]);
	}
	result += StringUtil::Format("\n[mpf] data statistics time: scan %.3f ms, tables %.3f ms (%.17g elements), paths "
	                             "%.3f ms (%.17g elements), sample %.3f ms (%.17g elements, %llu pieces)",
	                             scan_ms, table_ms, table_elements, paths_ms, paths_elements, sample_ms,
	                             sample_elements, sampled_pieces);
	return result;
}

} // namespace duckdb
