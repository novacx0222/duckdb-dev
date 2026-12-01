#include "duckdb/optimizer/join_order/mpf_data_stats.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/algorithm.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/thread.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/optimizer/join_order/mpf_plan_enumerator.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>

namespace duckdb {

static constexpr idx_t MPF_NO_RELATION = DConstants::INVALID_INDEX;
//! A variable's values index arrays: at most this many per row of the tables, plus a margin
static constexpr idx_t MPF_VALUES_PER_ROW = 16;
static constexpr idx_t MPF_VALUES_MARGIN = idx_t(1) << 20;
static constexpr idx_t MPF_MAX_DOMAIN = idx_t(1) << 30;
//! Elements that the per-table part touches per row (FULL), for AUTO: the scan, which also
//! counts the values (2), and an index on a column by which the table is not sorted (2)
static constexpr double MPF_TABLE_ELEMENTS_PER_ROW = 4;
//! threads 0: the threads of DuckDB from this many rows of all tables, else one
static constexpr idx_t MPF_PARALLEL_ROWS = 50000;
//! A pass over a table along an index is split into tasks of about this many rows
static constexpr idx_t MPF_TASK_ROWS = idx_t(1) << 18;
static constexpr idx_t MPF_MAX_THREADS = 64;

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
// Threads
//===--------------------------------------------------------------------===//
//! Runs batches of tasks on a few threads, the caller's included. The tasks of a batch write
//! to separate places; Run returns when all ran, and rethrows the first exception of one.
class MPFWorkers {
public:
	explicit MPFWorkers(idx_t count_p) : count(MaxValue<idx_t>(count_p, 1)) {
#ifdef DUCKDB_NO_THREADS
		count = 1;
#else
		for (idx_t i = 1; i < count; i++) {
			workers.emplace_back([this]() { Work(); });
		}
#endif
	}
	~MPFWorkers() {
#ifndef DUCKDB_NO_THREADS
		{
			std::lock_guard<std::mutex> guard(lock);
			stop = true;
		}
		wake.notify_all();
		for (auto &worker : workers) {
			worker.join();
		}
#endif
	}
	idx_t Count() const {
		return count;
	}
	void Run(vector<std::function<void()>> &tasks) {
#ifndef DUCKDB_NO_THREADS
		if (!workers.empty() && tasks.size() > 1) {
			{
				std::lock_guard<std::mutex> guard(lock);
				batch = &tasks;
				next = 0;
				finished = 0;
				error = nullptr;
				generation++;
			}
			wake.notify_all();
			Drain(tasks);
			std::exception_ptr failure;
			{
				std::unique_lock<std::mutex> guard(lock);
				done.wait(guard, [&]() { return finished == tasks.size() && active == 0; });
				batch = nullptr;
				failure = error;
				error = nullptr;
			}
			if (failure) {
				std::rethrow_exception(failure);
			}
			return;
		}
#endif
		for (auto &task : tasks) {
			task();
		}
	}

private:
	idx_t count;
#ifndef DUCKDB_NO_THREADS
	void Drain(vector<std::function<void()>> &tasks) {
		while (true) {
			const auto i = next.fetch_add(1);
			if (i >= tasks.size()) {
				return;
			}
			std::exception_ptr failure;
			try {
				tasks[i]();
			} catch (...) {
				failure = std::current_exception();
			}
			bool last;
			{
				std::lock_guard<std::mutex> guard(lock);
				if (failure && !error) {
					error = failure;
				}
				last = ++finished == tasks.size();
			}
			if (last) {
				done.notify_all();
			}
		}
	}
	void Work() {
		idx_t seen = 0;
		while (true) {
			vector<std::function<void()>> *tasks;
			{
				std::unique_lock<std::mutex> guard(lock);
				wake.wait(guard, [&]() { return stop || generation != seen; });
				if (stop) {
					return;
				}
				seen = generation;
				// Woken after the caller finished the batch alone
				if (!batch) {
					continue;
				}
				tasks = batch;
				active++;
			}
			Drain(*tasks);
			{
				std::lock_guard<std::mutex> guard(lock);
				active--;
			}
			done.notify_all();
		}
	}

	vector<std::thread> workers;
	std::mutex lock;
	std::condition_variable wake;
	std::condition_variable done;
	vector<std::function<void()>> *batch = nullptr;
	std::atomic<idx_t> next {0};
	idx_t finished = 0;
	idx_t active = 0;
	idx_t generation = 0;
	bool stop = false;
	std::exception_ptr error;
#endif
};

//! result[x] for x in [begin, end): the sum of `rest` over the other values of x in the index
static void MPFGather(const idx_t *offsets, const int32_t *other, const double *rest, double *result, idx_t begin,
                      idx_t end) {
	for (idx_t x = begin; x < end; x++) {
		double sum0 = 0, sum1 = 0;
		auto i = offsets[x];
		const auto stop = offsets[x + 1];
		for (; i + 1 < stop; i += 2) {
			sum0 += rest[other[i]];
			sum1 += rest[other[i + 1]];
		}
		if (i < stop) {
			sum0 += rest[other[i]];
		}
		result[x] = sum0 + sum1;
	}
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
		} else if (name == "max_ms") {
			options.max_ms = value;
		} else if (name == "gate") {
			options.gate = value;
		} else if (name == "ns") {
			if (value <= 0) {
				throw InvalidInputException("mpf_stats_options: ns must be more than 0, got '%s'", value_text);
			}
			options.ns = value;
		} else if (name == "threads") {
			options.threads = count(0);
		} else if (name == "exact_distinct") {
			options.exact_distinct = count(0);
			if (options.exact_distinct > 1) {
				throw InvalidInputException("mpf_stats_options: exact_distinct must be 0 or 1, got '%s'", value_text);
			}
		} else {
			throw InvalidInputException("mpf_stats_options: unknown option '%s' (sample, heavy, budget, max_ms, gate, "
			                            "ns, threads, exact_distinct, seed)",
			                            name);
		}
	}
}

string MPFStatsOptions::ToString() const {
	return StringUtil::Format(
	    "sample %llu, heavy %llu, budget %llu, max_ms %g, gate %g, ns %g, threads %llu, exact_distinct %llu, seed %llu",
	    sample, heavy, budget, max_ms, gate, ns, threads, exact_distinct, seed);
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
		relation_names.push_back(relation.name);
		relation_variables.push_back({relation.variables[0], relation.variables[1]});
	}
	columns.resize(relation_count);
	rows.assign(relation_count, 0);
	counts.resize(relation_count);
	sorted.assign(relation_count, {false, false});
	pair_sorted.assign(relation_count, false);
	adjacent_repeats.assign(relation_count, 0);
	distinct_source.assign(relation_count, DistinctSource::NONE);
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
	// In this thread: the transactions and columns, and the rows of the tables (without those
	// of this transaction), which bound the arrays of the values and choose the threads
	const auto n = stats.relation_count;
	vector<reference<DuckTransaction>> transactions;
	vector<reference<DataTable>> storages;
	vector<vector<StorageIndex>> storage_ids(n);
	idx_t stored_rows = 0;
	for (idx_t r = 0; r < n; r++) {
		auto &relation = query.relations[r];
		// A copy of the pointer: the query is const, the table is read
		auto table_entry = relation.table;
		auto &table = table_entry->Cast<DuckTableEntry>();
		storages.push_back(table.GetStorage());
		transactions.push_back(DuckTransaction::Get(context, table.catalog));
		for (auto &column : relation.table_columns) {
			storage_ids[r].push_back(table.GetStorageIndex(column));
		}
		stored_rows += storages.back().get().GetTotalRows();
	}
	idx_t threads = options.threads;
	if (threads == 0) {
		threads = stored_rows >= MPF_PARALLEL_ROWS
		              ? idx_t(MaxValue<int32_t>(TaskScheduler::GetScheduler(context).NumberOfThreads(), 1))
		              : 1;
	}
	// No more threads than tasks: a scan per table; for FULL an index per column of a table,
	// and the passes along them in parts of MPF_TASK_ROWS
	auto tasks_at_most = n;
	if (level == MPFStatsLevel::FULL) {
		tasks_at_most = MaxValue<idx_t>(2 * n, stored_rows / MPF_TASK_ROWS);
	}
	stats.threads = MinValue(MinValue(threads, MPF_MAX_THREADS), tasks_at_most);
	MPFWorkers workers(stats.threads);
	stats.threads = workers.Count();

	const auto value_limit = MinValue(MPF_VALUES_PER_ROW * stored_rows + MPF_VALUES_MARGIN, MPF_MAX_DOMAIN);
	vector<string> reasons(n);
	vector<char> scanned(n, 0);
	vector<std::function<void()>> tasks;
	for (idx_t r = 0; r < n; r++) {
		tasks.push_back([&, r]() {
			scanned[r] =
			    stats.ScanRelation(context, transactions[r], storages[r], storage_ids[r], r, value_limit, reasons[r]);
		});
	}
	workers.Run(tasks);
	for (idx_t r = 0; r < n; r++) {
		if (!scanned[r]) {
			reason = reasons[r];
			return nullptr;
		}
	}
	stats.scan_ms = MPFMsSince(scan_begin);

	idx_t total_rows = 0;
	for (idx_t r = 0; r < n; r++) {
		total_rows += stats.rows[r];
		for (idx_t k = 0; k < 2; k++) {
			const auto variable = stats.relation_variables[r][k];
			stats.domain[variable] = MaxValue(stats.domain[variable], idx_t(stats.counts[r][k].size()));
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
	for (idx_t r = 0; r < n; r++) {
		for (idx_t k = 0; k < 2; k++) {
			stats.counts[r][k].resize(stats.domain[stats.relation_variables[r][k]], 0);
		}
	}
	// The per-table part: what the estimates of any plan start from
	for (idx_t r = 0; r < n; r++) {
		for (auto variable : stats.relation_variables[r]) {
			stats.BaseValues(r, variable);
		}
		stats.BaseDistinct(r);
	}
	if (level == MPFStatsLevel::FULL) {
		stats.BuildIndexes(workers);
		stats.ComputeMarginals(workers);
	}
	return result;
}

bool MPFDataStats::ScanRelation(ClientContext &context, DuckTransaction &transaction, DataTable &storage,
                                const vector<StorageIndex> &storage_ids, idx_t r, idx_t value_limit, string &reason) {
	// The rows that the query sees: committed, and those of this transaction
	TableScanState state;
	storage.InitializeScan(context, transaction, state, storage_ids);
	DataChunk chunk;
	chunk.Initialize(context, {LogicalType::INTEGER, LogicalType::INTEGER});
	auto &column0 = columns[r][0];
	auto &column1 = columns[r][1];
	auto &count0 = counts[r][0];
	auto &count1 = counts[r][1];
	column0.reserve(storage.GetTotalRows());
	column1.reserve(storage.GetTotalRows());
	auto &name = relation_names[r];
	// Whether the table is sorted by each column and by the pairs, and the rows equal to the one
	// before: keys are never negative, so the first row is sorted and not a repeat
	bool sorted0 = true, sorted1 = true, sorted01 = true, sorted10 = true;
	idx_t repeats = 0;
	int32_t previous0 = -1, previous1 = -1;
	int32_t largest0 = -1, largest1 = -1;
	while (true) {
		chunk.Reset();
		storage.Scan(transaction, chunk, state);
		const auto count = chunk.size();
		if (count == 0) {
			break;
		}
		UnifiedVectorFormat format0, format1;
		chunk.data[0].ToUnifiedFormat(count, format0);
		chunk.data[1].ToUnifiedFormat(count, format1);
		if (!format0.validity.AllValid() || !format1.validity.AllValid()) {
			for (idx_t i = 0; i < count; i++) {
				if (!format0.validity.RowIsValid(format0.sel->get_index(i)) ||
				    !format1.validity.RowIsValid(format1.sel->get_index(i))) {
					reason = "a NULL key in " + name;
					return false;
				}
			}
		}
		const auto begin = column0.size();
		if (begin + count >= idx_t(NumericLimits<uint32_t>::Maximum())) {
			reason = "too many rows in " + name;
			return false;
		}
		column0.resize(begin + count);
		column1.resize(begin + count);
		const auto data0 = UnifiedVectorFormat::GetData<int32_t>(format0);
		const auto data1 = UnifiedVectorFormat::GetData<int32_t>(format1);
		auto out0 = column0.data() + begin;
		auto out1 = column1.data() + begin;
		int32_t any = 0, chunk_largest0 = 0, chunk_largest1 = 0;
		for (idx_t i = 0; i < count; i++) {
			const auto x = data0[format0.sel->get_index(i)];
			const auto y = data1[format1.sel->get_index(i)];
			out0[i] = x;
			out1[i] = y;
			any |= x | y;
			chunk_largest0 = MaxValue(chunk_largest0, x);
			chunk_largest1 = MaxValue(chunk_largest1, y);
		}
		if (any < 0) {
			reason = "a negative key in " + name;
			return false;
		}
		for (idx_t k = 0; k < 2; k++) {
			const auto largest = idx_t(k == 0 ? chunk_largest0 : chunk_largest1);
			if (largest >= value_limit) {
				reason = StringUtil::Format("keys of v%llu up to %llu, too sparse for arrays", relation_variables[r][k],
				                            largest);
				return false;
			}
			auto &values = k == 0 ? count0 : count1;
			if (largest >= values.size()) {
				values.resize(MinValue(MaxValue(largest + 1, 2 * idx_t(values.size())), value_limit), 0);
			}
		}
		largest0 = MaxValue(largest0, chunk_largest0);
		largest1 = MaxValue(largest1, chunk_largest1);
		auto c0 = count0.data();
		auto c1 = count1.data();
		for (idx_t i = 0; i < count; i++) {
			const auto x = out0[i];
			const auto y = out1[i];
			c0[x]++;
			c1[y]++;
			sorted0 &= x >= previous0;
			sorted1 &= y >= previous1;
			sorted01 &= (x > previous0) | ((x == previous0) & (y >= previous1));
			sorted10 &= (y > previous1) | ((y == previous1) & (x >= previous0));
			repeats += (x == previous0) & (y == previous1);
			previous0 = x;
			previous1 = y;
		}
	}
	rows[r] = column0.size();
	count0.resize(idx_t(largest0 + 1));
	count1.resize(idx_t(largest1 + 1));
	sorted[r] = {sorted0, sorted1};
	pair_sorted[r] = sorted01 || sorted10;
	adjacent_repeats[r] = repeats;
	return true;
}

void MPFDataStats::BuildIndex(idx_t relation, idx_t slot, Index &index) const {
	auto &values = counts[relation][slot];
	index.offsets.resize(values.size() + 1);
	index.offsets[0] = 0;
	for (idx_t x = 0; x < values.size(); x++) {
		index.offsets[x + 1] = index.offsets[x] + values[x];
	}
	auto &others = columns[relation][1 - slot];
	if (sorted[relation][slot]) {
		// The rows of each value are together, in the order of the values: the table itself
		index.other = others.data();
		return;
	}
	// In the order of the rows, as a stable sort
	auto &keys = columns[relation][slot];
	index.own.resize(keys.size());
	vector<idx_t> fill(index.offsets.begin(), index.offsets.end() - 1);
	for (idx_t i = 0; i < keys.size(); i++) {
		index.own[fill[keys[i]]++] = others[i];
	}
	index.other = index.own.data();
}

void MPFDataStats::BuildIndexes(MPFWorkers &workers) {
	const auto begin = MPFStatsClock::now();
	// The indexes that the paths walk (on the end column of an end table of a piece) and those
	// that the samples walk (Sampled: from the end with the lower variable index)
	vector<pair<idx_t, idx_t>> needed;
	auto need = [&](idx_t relation, idx_t variable) {
		const auto slot = Slot(relation, variable);
		if (!indexes[relation][slot]) {
			indexes[relation][slot] = make_uniq<Index>();
			needed.emplace_back(relation, slot);
		}
	};
	for (idx_t lo = 0; lo < relation_count; lo++) {
		for (idx_t hi = lo + 1; hi < relation_count; hi++) {
			need(rel_at[lo], var_at[lo]);
			need(rel_at[hi], var_at[hi + 1]);
			const bool forward = var_at[lo] < var_at[hi + 1];
			for (idx_t p = lo; p <= hi; p++) {
				need(rel_at[p], forward ? var_at[p] : var_at[p + 1]);
			}
		}
	}
	vector<std::function<void()>> tasks;
	for (auto &entry : needed) {
		const auto relation = entry.first;
		const auto slot = entry.second;
		tasks.push_back([this, relation, slot]() { BuildIndex(relation, slot, *indexes[relation][slot]); });
	}
	workers.Run(tasks);
	for (auto &entry : needed) {
		if (!sorted[entry.first][entry.second]) {
			table_elements += 2 * double(rows[entry.first]);
		}
	}
	table_ms += MPFMsSince(begin);
}

void MPFDataStats::ComputeMarginals(MPFWorkers &workers) {
	// By piece length: those of a piece need those of the piece without its end table
	struct Job {
		idx_t key;
		idx_t table;
		const Index *index;
		const vector<double> *rest;
		vector<double> result;
	};
	for (idx_t length = 1; length < relation_count; length++) {
		vector<Job> jobs;
		for (idx_t lo = 0; lo + length < relation_count; lo++) {
			const auto hi = lo + length;
			for (idx_t side = 0; side < 2; side++) {
				Job job;
				job.key = (lo * relation_count + hi) * 2 + side;
				const auto end = side == 0 ? var_at[lo] : var_at[hi + 1];
				job.table = side == 0 ? rel_at[lo] : rel_at[hi];
				job.rest = side == 0 ? &Marginal(lo + 1, hi, 0) : &Marginal(lo, hi - 1, 1);
				job.index = &GetIndex(job.table, end);
				job.result.assign(domain[end], 0.0);
				jobs.push_back(std::move(job));
			}
		}
		const auto begin = MPFStatsClock::now();
		vector<std::function<void()>> tasks;
		for (auto &job : jobs) {
			// Large tables in parts with about as many rows each
			const auto table_rows = rows[job.table];
			const auto values = job.result.size();
			const auto parts =
			    workers.Count() > 1 ? MaxValue<idx_t>(1, MinValue(table_rows / MPF_TASK_ROWS, 4 * workers.Count())) : 1;
			auto &offsets = job.index->offsets;
			idx_t x_begin = 0;
			for (idx_t part = 1; part <= parts; part++) {
				idx_t x_end = values;
				if (part < parts) {
					const auto target = table_rows * part / parts;
					x_end = idx_t(std::upper_bound(offsets.begin(), offsets.begin() + int64_t(values) + 1, target) -
					              offsets.begin()) -
					        1;
					x_end = MaxValue(x_end, x_begin);
				}
				if (x_end > x_begin) {
					auto *target_job = &job;
					tasks.push_back([target_job, x_begin, x_end]() {
						MPFGather(target_job->index->offsets.data(), target_job->index->other, target_job->rest->data(),
						          target_job->result.data(), x_begin, x_end);
					});
				}
				x_begin = x_end;
			}
		}
		workers.Run(tasks);
		for (auto &job : jobs) {
			paths_elements += double(rows[job.table]);
			marginals.emplace(job.key, std::move(job.result));
		}
		paths_ms += MPFMsSince(begin);
	}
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
	auto &result = degrees[relation][Slot(relation, variable)];
	if (result.empty()) {
		auto &values = counts[relation][Slot(relation, variable)];
		result.assign(values.begin(), values.end());
	}
	return result;
}

double MPFDataStats::BaseValues(idx_t relation, idx_t variable) {
	auto &result = base_values[relation][Slot(relation, variable)];
	if (result < 0) {
		auto &values = counts[relation][Slot(relation, variable)];
		const auto begin = MPFStatsClock::now();
		result = double(std::count_if(values.begin(), values.end(), [](uint32_t c) { return c > 0; }));
		table_ms += MPFMsSince(begin);
	}
	return result;
}

const MPFDataStats::Index &MPFDataStats::GetIndex(idx_t relation, idx_t variable) {
	const auto slot = Slot(relation, variable);
	auto &result = indexes[relation][slot];
	if (!result) {
		const auto begin = MPFStatsClock::now();
		auto index = make_uniq<Index>();
		BuildIndex(relation, slot, *index);
		if (!sorted[relation][slot]) {
			table_elements += 2 * double(rows[relation]);
		}
		result = std::move(index);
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
	if (result >= 0) {
		return result;
	}
	if (pair_sorted[relation]) {
		// Sorted by the pairs: a repeated pair is a row equal to the one before
		result = double(rows[relation] - adjacent_repeats[relation]);
		distinct_source[relation] = DistinctSource::SORTED;
	} else if (options.exact_distinct) {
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
		distinct_source[relation] = DistinctSource::EXACT;
		table_elements += double(rows[relation]);
		table_ms += MPFMsSince(begin);
	} else {
		// SPALM needs tables without repeated (row, col) pairs
		result = double(rows[relation]);
		distinct_source[relation] = DistinctSource::ROWS;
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
	// Not computed up front (ComputeMarginals): the piece without its end table, then a pass
	// over that table along its index. References to the elements of an unordered_map stay
	// valid when it grows.
	const auto table = side == 0 ? rel_at[lo] : rel_at[hi];
	const auto end = side == 0 ? var_at[lo] : var_at[hi + 1];
	auto &rest = side == 0 ? Marginal(lo + 1, hi, 0) : Marginal(lo, hi - 1, 1);
	auto &index = GetIndex(table, end);
	const auto begin = MPFStatsClock::now();
	vector<double> result(domain[end], 0.0);
	MPFGather(index.offsets.data(), index.other, rest.data(), result.data(), 0, result.size());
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
	static constexpr const char *SOURCES[] = {"none", "sorted", "exact", "rows"};
	for (idx_t r = 0; r < relation_count; r++) {
		string order;
		for (idx_t k = 0; k < 2; k++) {
			if (sorted[r][k]) {
				order += (order.empty() ? ", sorted by v" : " and v") + to_string(relation_variables[r][k]);
			}
		}
		result += StringUtil::Format("\n[mpf] data of %s: rows %llu, v%llu %.17g values, v%llu %.17g values, "
		                             "distinct pairs %.17g (%s)%s",
		                             relation_labels[r], rows[r], relation_variables[r][0], base_values[r][0],
		                             relation_variables[r][1], base_values[r][1], base_distinct[r],
		                             SOURCES[idx_t(distinct_source[r])], order);
	}
	result += StringUtil::Format("\n[mpf] data statistics time: scan %.3f ms, tables %.3f ms (%.17g elements), paths "
	                             "%.3f ms (%.17g elements), sample %.3f ms (%.17g elements, %llu pieces), threads %llu",
	                             scan_ms, table_ms, table_elements, paths_ms, paths_elements, sample_ms,
	                             sample_elements, sampled_pieces, threads);
	return result;
}

} // namespace duckdb
