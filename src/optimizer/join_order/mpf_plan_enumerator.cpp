#include "duckdb/optimizer/join_order/mpf_plan_enumerator.hpp"

#include "duckdb/common/algorithm.hpp"
#include "duckdb/common/map.hpp"
#include "duckdb/common/pair.hpp"
#include "duckdb/common/string_util.hpp"

#include <cmath>
#include <tuple>

namespace duckdb {

//! Relation sets are visited one by one, and each set is split in all ways
static constexpr idx_t MPF_MAX_RELATIONS = 12;
static constexpr idx_t MPF_MAX_VARIABLES = 64;
//! Plans of a query share nodes, but their number still grows very fast
static constexpr idx_t MPF_MAX_PLAN_NODES = 1000000;

static mpf_set_t MPFSetOf(idx_t index) {
	return mpf_set_t(1) << index;
}

static idx_t MPFSetSize(mpf_set_t set) {
	idx_t size = 0;
	for (; set; set &= set - 1) {
		size++;
	}
	return size;
}

MPFPlanEnumerator::MPFPlanEnumerator(const MPFQuery &query, MPFPlannerType planner, MPFCostOptions cost_options,
                                     unique_ptr<MPFDataStats> data_stats, MPFRootAggregate root_aggregate)
    : query(query), planner(planner), cost_options(std::move(cost_options)), data_stats(std::move(data_stats)),
      root_aggregate(root_aggregate) {
}

const MPFPlanNode &MPFPlanEnumerator::AddNode(MPFPlanNodeType type, mpf_set_t relations, mpf_set_t output_variables,
                                              idx_t value_columns, idx_t matmul_regions,
                                              optional_ptr<const MPFPlanNode> left,
                                              optional_ptr<const MPFPlanNode> right, string description,
                                              vector<mpf_set_t> unique_keys, vector<mpf_set_t> aggregate_keys,
                                              bool is_matmul) {
	mpf_set_t future_variables = 0;
	for (idx_t i = 0; i < relation_variables.size(); i++) {
		if (!(relations & MPFSetOf(i))) {
			future_variables |= relation_variables[i];
		}
	}
	auto node = make_uniq<MPFPlanNode>();
	node->type = type;
	node->relations = relations;
	node->output_variables = output_variables;
	node->required_variables = output_variables & (query_variables | future_variables);
	node->value_columns = value_columns;
	node->matmul_regions = matmul_regions;
	node->unique_keys = std::move(unique_keys);
	node->aggregate_keys = std::move(aggregate_keys);
	node->left = left;
	node->right = right;
	node->description = std::move(description);
	node->is_matmul = is_matmul;
	Estimate(*node);
	nodes.push_back(std::move(node));
	return *nodes.back();
}

string MPFPlanEnumerator::VariablesToString(mpf_set_t variables) const {
	vector<string> names;
	for (idx_t i = 0; i < query.variables.size(); i++) {
		if (variables & MPFSetOf(i)) {
			names.push_back("v" + to_string(i));
		}
	}
	// Sorted as text, the same way as the sides of a join
	std::sort(names.begin(), names.end());
	return "[" + StringUtil::Join(names, ",") + "]";
}

//! Whether one of the keys is in these variables
static bool HasKeyIn(const vector<mpf_set_t> &keys, mpf_set_t variables) {
	for (auto &key : keys) {
		if (!(key & ~variables)) {
			return true;
		}
	}
	return false;
}

//! Whether the rows of the node differ on these variables
static bool HasUniqueKeyIn(const MPFPlanNode &node, mpf_set_t variables) {
	return HasKeyIn(node.unique_keys, variables);
}

//! A superset of a key is a key too, so it says nothing
static vector<mpf_set_t> KeepMinimalKeys(const vector<mpf_set_t> &keys) {
	vector<mpf_set_t> result;
	for (auto &key : keys) {
		bool is_minimal = true;
		for (auto &other : keys) {
			if (other != key && !(other & ~key)) {
				is_minimal = false;
			}
		}
		if (is_minimal && std::find(result.begin(), result.end(), key) == result.end()) {
			result.push_back(key);
		}
	}
	return result;
}

const MPFPlanNode &MPFPlanEnumerator::AddScan(idx_t relation_id) {
	vector<mpf_set_t> unique_keys;
	if (query.has_hints) {
		for (auto &key : query.relations[relation_id].unique_keys) {
			mpf_set_t key_variables = 0;
			for (auto &variable : key) {
				key_variables |= MPFSetOf(variable);
			}
			unique_keys.push_back(key_variables);
		}
		if (unique_keys.empty()) {
			// All variables with the row numbers
			unique_keys.push_back(relation_variables[relation_id]);
		}
	}
	// Whatever the hints say, a table can repeat rows
	return AddNode(MPFPlanNodeType::SCAN, MPFSetOf(relation_id), relation_variables[relation_id],
	               query.relations[relation_id].measures.size(), 0, nullptr, nullptr,
	               "S(" + relation_labels[relation_id] + ")", KeepMinimalKeys(unique_keys), vector<mpf_set_t>());
}

//! A row of the join is a pair of rows, so two keys together are a key. If the
//! join variables have a key of one side, a row of the other side matches at most
//! once, so the keys of that side stay keys.
static vector<mpf_set_t> JoinKeys(const vector<mpf_set_t> &left_keys, const vector<mpf_set_t> &right_keys,
                                  mpf_set_t join_variables) {
	vector<mpf_set_t> keys;
	for (auto &left_key : left_keys) {
		for (auto &right_key : right_keys) {
			keys.push_back(left_key | right_key);
		}
	}
	if (HasKeyIn(right_keys, join_variables)) {
		keys.insert(keys.end(), left_keys.begin(), left_keys.end());
	}
	if (HasKeyIn(left_keys, join_variables)) {
		keys.insert(keys.end(), right_keys.begin(), right_keys.end());
	}
	return KeepMinimalKeys(keys);
}

const MPFPlanNode &MPFPlanEnumerator::AddJoin(const MPFPlanNode &left, const MPFPlanNode &right) {
	const auto &first = left.description < right.description ? left.description : right.description;
	const auto &second = left.description < right.description ? right.description : left.description;

	const auto join_variables = left.output_variables & right.output_variables;
	return AddNode(MPFPlanNodeType::JOIN, left.relations | right.relations,
	               left.output_variables | right.output_variables, left.value_columns + right.value_columns,
	               left.matmul_regions + right.matmul_regions, &left, &right,
	               "J" + VariablesToString(join_variables) + "(" + first + " " + second + ")",
	               JoinKeys(left.unique_keys, right.unique_keys, join_variables),
	               JoinKeys(left.aggregate_keys, right.aggregate_keys, join_variables));
}

const MPFPlanNode &MPFPlanEnumerator::AddProject(MPFPlanNodeType type, const string &name, const MPFPlanNode &child) {
	// No rows are merged, so the other variables can go, and the keys without them stay
	auto keys_kept = [&](const vector<mpf_set_t> &keys) {
		vector<mpf_set_t> result;
		for (auto &key : keys) {
			if (!(key & ~child.required_variables)) {
				result.push_back(key);
			}
		}
		return result;
	};
	return AddNode(type, child.relations, child.required_variables, 1, child.matmul_regions, &child, nullptr,
	               name + VariablesToString(child.required_variables) + "(" + child.description + ")",
	               keys_kept(child.unique_keys), keys_kept(child.aggregate_keys));
}

const MPFPlanNode &MPFPlanEnumerator::ProjectValues(const MPFPlanNode &side) {
	return side.value_columns == 1 ? side : AddProject(MPFPlanNodeType::PROJECT, "P", side);
}

//! A MatMul is C(row, column) = SUM(A(row, k) * B(k, column)). A coordinate may
//! repeat, since SPALM can sum the entries in the CSR (SET spalm_duplicates).
bool MPFPlanEnumerator::IsMatMul(mpf_set_t groups, const MPFPlanNode &node) const {
	if (node.type != MPFPlanNodeType::JOIN || (node.relations & null_group_relations)) {
		return false;
	}
	const auto join_variables = node.left->output_variables & node.right->output_variables;
	if (MPFSetSize(join_variables) != 1 || ((groups | join_variables) & ~integer_variables)) {
		return false;
	}
	// A join variable is in both sides, so with one group per side it is summed out
	return MPFSetSize(groups) == 2 && MPFSetSize(groups & node.left->output_variables) == 1 &&
	       MPFSetSize(groups & node.right->output_variables) == 1;
}

const MPFPlanNode &MPFPlanEnumerator::AddAggregate(const MPFPlanNode &child) {
	// The groups are all the variables that are still needed, so the aggregate
	// removes the others
	reference<const MPFPlanNode> input = child;
	const auto is_matmul = IsMatMul(child.required_variables, child);
	if (is_matmul) {
		auto &left = ProjectValues(*child.left);
		auto &right = ProjectValues(*child.right);
		if (&left != child.left.get() || &right != child.right.get()) {
			input = AddJoin(left, right);
		}
	}
	// The groups are a key whether DuckDB or SPALM computes the aggregate: SPALM emits
	// one entry per cell of the result
	return AddNode(MPFPlanNodeType::AGGREGATE, child.relations, child.required_variables, 1,
	               input.get().matmul_regions + (is_matmul ? 1 : 0), input.get(), nullptr,
	               "A" + VariablesToString(child.required_variables) + "(" + input.get().description + ")",
	               query.has_hints ? vector<mpf_set_t> {child.required_variables} : vector<mpf_set_t>(),
	               vector<mpf_set_t> {child.required_variables}, is_matmul);
}

const MPFPlanNode &MPFPlanEnumerator::AddAggregateOrOmit(const MPFPlanNode &child) {
	if (HasUniqueKeyIn(child, child.required_variables)) {
		return AddProject(MPFPlanNodeType::OMITTED_AGGREGATE, "O", child);
	}
	return AddAggregate(child);
}

const MPFPlanNode &MPFPlanEnumerator::AddRoot(const MPFPlanNode &child) {
	// One row per group, so the SUM of a group is its product, and the plan can end
	// with only that. Keys from hints cannot drop it: if one is wrong, the groups
	// with more rows would come out as several rows instead of their sum. Without
	// groups, the SUM has a row even when there are no rows below.
	if (root_aggregate == MPFRootAggregate::OMIT && child.required_variables &&
	    HasKeyIn(child.aggregate_keys, child.required_variables)) {
		return AddProject(MPFPlanNodeType::OMITTED_AGGREGATE, "O", child);
	}
	return AddAggregate(child);
}

bool MPFPlanEnumerator::CanPushDownAggregate(const MPFPlanNode &node) const {
	// An aggregate that removes no variables merges nothing
	if (!(node.output_variables & ~node.required_variables)) {
		return false;
	}
	if (planner == MPFPlannerType::CS_PLUS) {
		return true;
	}
	// Simple coalescing grouping: the node has all the factors of the product.
	// CS+ only relies on SUM distributing over the join.
	return (node.relations & measure_relations) == measure_relations;
}

void MPFPlanEnumerator::Keep(vector<reference<const MPFPlanNode>> &set_plans, const MPFPlanNode &node) {
	set_plans.push_back(node);
	// The aggregate of the complete plan is the one of the query
	if (node.relations != all_relations && CanPushDownAggregate(node)) {
		set_plans.push_back(AddAggregateOrOmit(node));
	}
}

//===--------------------------------------------------------------------===//
// Estimates and costs
//===--------------------------------------------------------------------===//
//! The distinct tuples of n rows drawn evenly from `combinations` values
static double MPFDistinctOfDraws(double combinations, double rows) {
	const auto draws_per_value = rows / combinations;
	if (!(draws_per_value > 1e-9)) {
		return rows;
	}
	return combinations * -std::expm1(-draws_per_value);
}

static constexpr double MPF_MILLION = 1e6;

double MPFPlanEnumerator::DistinctCount(const MPFPlanNode &node, idx_t variable) const {
	double distinct_count = node.rows;
	if (variable >= query.variables.size()) {
		// The row numbers of a relation
		distinct_count = query.relations[variable - query.variables.size()].cardinality;
	} else {
		// Every relation with the variable keeps only the values that it has
		for (idx_t i = 0; i < relation_distinct_counts.size(); i++) {
			if ((node.relations & MPFSetOf(i)) && relation_distinct_counts[i][variable] > 0) {
				distinct_count = MinValue(distinct_count, relation_distinct_counts[i][variable]);
			}
		}
	}
	return MaxValue<double>(MinValue(distinct_count, node.rows), 1);
}

double MPFPlanEnumerator::DistinctTuples(const MPFPlanNode &node, mpf_set_t variables) const {
	if (!variables) {
		return 1;
	}
	if (HasUniqueKeyIn(node, variables)) {
		return node.rows;
	}
	double combinations = 1;
	for (auto set = variables; set; set &= set - 1) {
		combinations *= DistinctCount(node, idx_t(__builtin_ctzll(set)));
	}
	if (MPFSetSize(variables) == 1) {
		return combinations;
	}
	double result;
	switch (node.type) {
	case MPFPlanNodeType::PROJECT:
	case MPFPlanNodeType::OMITTED_AGGREGATE:
		result = DistinctTuples(*node.left, variables);
		break;
	case MPFPlanNodeType::AGGREGATE:
		// The groups are the distinct tuples of the input on them
		result = variables == node.output_variables ? node.rows : DistinctTuples(*node.left, variables);
		break;
	case MPFPlanNodeType::JOIN: {
		auto &left = *node.left;
		auto &right = *node.right;
		const auto join_variables = left.output_variables & right.output_variables;
		if (join_variables & ~variables) {
			// A join variable is projected out: as if the rows were drawn evenly
			result = MPFDistinctOfDraws(combinations, node.rows);
			break;
		}
		// Like the rows of the join, on the tuples of each side
		result = DistinctTuples(left, variables & left.output_variables) *
		         DistinctTuples(right, variables & right.output_variables);
		for (auto set = join_variables; set; set &= set - 1) {
			const auto variable = idx_t(__builtin_ctzll(set));
			result /= MaxValue(DistinctCount(left, variable), DistinctCount(right, variable));
		}
		break;
	}
	default:
		result = MPFDistinctOfDraws(combinations, node.rows);
		break;
	}
	return MaxValue<double>(MinValue(MinValue(result, combinations), node.rows), 1);
}

void MPFPlanEnumerator::EstimateRows(MPFPlanNode &node) const {
	switch (node.type) {
	case MPFPlanNodeType::SCAN:
		node.rows = query.relations[idx_t(__builtin_ctzll(node.relations))].cardinality;
		break;
	case MPFPlanNodeType::JOIN: {
		auto &left = *node.left;
		auto &right = *node.right;
		double rows = left.rows * right.rows;
		for (auto set = left.output_variables & right.output_variables; set; set &= set - 1) {
			const auto variable = idx_t(__builtin_ctzll(set));
			rows /= MaxValue(DistinctCount(left, variable), DistinctCount(right, variable));
		}
		node.rows = MaxValue<double>(rows, 1);
		break;
	}
	case MPFPlanNodeType::PROJECT:
	case MPFPlanNodeType::OMITTED_AGGREGATE:
		node.rows = node.left->rows;
		break;
	case MPFPlanNodeType::AGGREGATE:
		node.rows = DistinctTuples(*node.left, node.output_variables);
		break;
	}
}

void MPFPlanEnumerator::Estimate(MPFPlanNode &node) const {
	if (data_stats) {
		node.rows = data_stats->Rows(node);
	} else {
		EstimateRows(node);
	}
	MPFCostFeatures features {};
	AddOwnFeatures(node, features);
	const auto kernel_models = cost_options.HasKernelModels();
	node.cost = cost_options.weights.Cost(features, kernel_models);
	if (node.is_matmul && kernel_models) {
		// The model of the kernel in place of dense_out, spalm_out, lib_products and lib_mn
		const auto kernel_features = KernelFeatures(node);
		node.kernel = cost_options.ChooseKernel(kernel_features);
		node.cost += cost_options.weights.KernelCost(node.kernel, kernel_features);
	}
	if (node.is_matmul) {
		// SPALM runs instead of the join below
		node.cost += node.left->left->cost + node.left->right->cost;
	} else {
		node.cost += (node.left ? node.left->cost : 0) + (node.right ? node.right->cost : 0);
	}
}

void MPFPlanEnumerator::AddOwnFeatures(const MPFPlanNode &node, MPFCostFeatures &features) const {
	auto add = [&](MPFCostFeature feature, double rows) {
		features[idx_t(feature)] += rows / MPF_MILLION;
	};
	switch (node.type) {
	case MPFPlanNodeType::SCAN:
		add(MPFCostFeature::SCAN, node.rows);
		break;
	case MPFPlanNodeType::PROJECT:
	case MPFPlanNodeType::OMITTED_AGGREGATE:
		add(MPFCostFeature::PROJ, node.left->rows);
		break;
	case MPFPlanNodeType::JOIN:
		// The build side of a hash join is the smaller one
		add(MPFCostFeature::PROBE, MaxValue(node.left->rows, node.right->rows));
		add(MPFCostFeature::BUILD, MinValue(node.left->rows, node.right->rows));
		add(MPFCostFeature::JOIN_OUT, node.rows);
		break;
	case MPFPlanNodeType::AGGREGATE: {
		if (!node.is_matmul) {
			add(MPFCostFeature::GB_IN, node.left->rows);
			add(MPFCostFeature::GB_OUT, node.rows);
			break;
		}
		// C(row, column) = SUM(A(row, k) * B(k, column)) over the join below
		auto &join = *node.left;
		auto &left = *join.left;
		auto &right = *join.right;
		const auto join_variable = left.output_variables & right.output_variables;
		const auto row = node.output_variables & left.output_variables;
		const auto column = node.output_variables & right.output_variables;
		const auto cells = MatMulCells(node);
		add(MPFCostFeature::SPALM_IN, left.rows + right.rows);
		if (data_stats) {
			add(MPFCostFeature::DUPS, left.rows - data_stats->Distinct(left, row | join_variable));
			add(MPFCostFeature::DUPS, right.rows - data_stats->Distinct(right, column | join_variable));
		} else {
			add(MPFCostFeature::DUPS, left.rows - DistinctTuples(left, row | join_variable));
			add(MPFCostFeature::DUPS, right.rows - DistinctTuples(right, column | join_variable));
		}
		add(MPFCostFeature::DENSE_OUT, cells);
		add(MPFCostFeature::SPALM_OUT, node.rows);
		features[idx_t(MPFCostFeature::N_SPALM)] += 1;
		add(MPFCostFeature::LIB_PRODUCTS, join.rows);
		add(MPFCostFeature::LIB_MN, cells);
		break;
	}
	}
}

double MPFPlanEnumerator::MatMulCells(const MPFPlanNode &node) const {
	D_ASSERT(node.is_matmul);
	if (data_stats) {
		return data_stats->Cells(node);
	}
	auto &left = *node.left->left;
	auto &right = *node.left->right;
	const auto row = node.output_variables & left.output_variables;
	const auto column = node.output_variables & right.output_variables;
	return DistinctCount(left, idx_t(__builtin_ctzll(row))) * DistinctCount(right, idx_t(__builtin_ctzll(column)));
}

MPFKernelFeatures MPFPlanEnumerator::KernelFeatures(const MPFPlanNode &node) const {
	D_ASSERT(node.is_matmul);
	auto &join = *node.left;
	MPFKernelFeatures features {};
	features[idx_t(MPFKernelFeature::PRODUCTS)] = join.rows / MPF_MILLION;
	features[idx_t(MPFKernelFeature::MN)] = MatMulCells(node) / MPF_MILLION;
	features[idx_t(MPFKernelFeature::NNZ)] = node.rows / MPF_MILLION;
	features[idx_t(MPFKernelFeature::INPUT)] = (join.left->rows + join.right->rows) / MPF_MILLION;
	features[idx_t(MPFKernelFeature::CALL)] = 1;
	return features;
}

void MPFPlanEnumerator::AddPlanFeatures(const MPFPlanNode &node, MPFCostFeatures &features) const {
	AddOwnFeatures(node, features);
	if (node.is_matmul) {
		AddPlanFeatures(*node.left->left, features);
		AddPlanFeatures(*node.left->right, features);
		return;
	}
	if (node.left) {
		AddPlanFeatures(*node.left, features);
	}
	if (node.right) {
		AddPlanFeatures(*node.right, features);
	}
}

MPFCostFeatures MPFPlanEnumerator::PlanFeatures(const MPFPlanNode &plan) const {
	MPFCostFeatures features {};
	AddPlanFeatures(plan, features);
	return features;
}

double MPFPlanEnumerator::Rank(const MPFPlanNode &node, bool is_complete) const {
	return node.cost + (is_complete ? 0 : cost_options.weights.carry * node.rows / MPF_MILLION);
}

void MPFPlanEnumerator::Prune(vector<reference<const MPFPlanNode>> &set_plans, bool is_complete) {
	if (!cost_options.Prunes()) {
		return;
	}
	// With an O root possible, the aggregate keys decide whether a parent can drop the
	// aggregate of the query, so they are part of the class
	const auto with_aggregate_keys = root_aggregate == MPFRootAggregate::OMIT;
	map<std::tuple<mpf_set_t, vector<mpf_set_t>, vector<mpf_set_t>>, vector<reference<const MPFPlanNode>>> classes;
	for (auto &node : set_plans) {
		auto keys = node.get().unique_keys;
		std::sort(keys.begin(), keys.end());
		vector<mpf_set_t> aggregate_keys;
		if (with_aggregate_keys) {
			aggregate_keys = node.get().aggregate_keys;
			std::sort(aggregate_keys.begin(), aggregate_keys.end());
		}
		classes[std::make_tuple(node.get().output_variables, std::move(keys), std::move(aggregate_keys))].push_back(
		    node);
	}
	vector<reference<const MPFPlanNode>> kept;
	for (auto &entry : classes) {
		auto &members = entry.second;
		std::sort(members.begin(), members.end(), [&](const MPFPlanNode &left, const MPFPlanNode &right) {
			const auto left_rank = Rank(left, is_complete);
			const auto right_rank = Rank(right, is_complete);
			return left_rank != right_rank ? left_rank < right_rank : left.description < right.description;
		});
		const auto best = Rank(members[0], is_complete);
		for (idx_t i = 0; i < members.size(); i++) {
			if (cost_options.top_k > 0 && i >= cost_options.top_k) {
				break;
			}
			if (cost_options.ratio > 0 && best > 0 && Rank(members[i], is_complete) > cost_options.ratio * best) {
				break;
			}
			kept.push_back(members[i]);
		}
	}
	if (!is_complete) {
		subplans_seen += set_plans.size();
		subplans_kept += kept.size();
		subplan_classes += classes.size();
	}
	set_plans = std::move(kept);
}

bool MPFPlanEnumerator::Solve(string &reason) {
	const auto relation_count = query.relations.size();
	if (relation_count > MPF_MAX_RELATIONS) {
		reason = to_string(relation_count) + " relations";
		return false;
	}
	if (query.variables.size() + relation_count > MPF_MAX_VARIABLES) {
		reason = to_string(query.variables.size()) + " variables";
		return false;
	}

	all_relations = MPFSetOf(relation_count) - 1;
	for (idx_t i = 0; i < query.variables.size(); i++) {
		auto &variable = query.variables[i];
		if (variable.is_query_variable) {
			query_variables |= MPFSetOf(i);
		}
		// The columns of an equi-join have the same type, or there would be a cast
		if (variable.columns[0].type == LogicalType::INTEGER) {
			integer_variables |= MPFSetOf(i);
		}
	}
	for (idx_t i = 0; i < relation_count; i++) {
		auto &relation = query.relations[i];
		mpf_set_t variables = 0;
		for (auto &variable : relation.variables) {
			variables |= MPFSetOf(variable);
		}
		// With hints, a relation without a key can repeat rows. Row numbers tell these
		// rows apart, like the row id of a non-functional relation of the Java planners.
		// Nothing reads them: an aggregate that removes them merges the repeated rows,
		// since it groups by the other variables.
		if (query.has_hints && relation.unique_keys.empty()) {
			variables |= MPFSetOf(query.variables.size() + i);
		}
		relation_variables.push_back(variables);
		vector<double> distinct_counts(query.variables.size(), 0);
		for (idx_t v = 0; v < relation.variables.size(); v++) {
			distinct_counts[relation.variables[v]] =
			    v < relation.distinct_counts.size() ? relation.distinct_counts[v] : relation.cardinality;
		}
		relation_distinct_counts.push_back(std::move(distinct_counts));
		if (!relation.measures.empty()) {
			measure_relations |= MPFSetOf(i);
		}
		if (relation.can_add_null_groups) {
			null_group_relations |= MPFSetOf(i);
		}
		auto label = relation.name;
		for (idx_t other = 0; other < relation_count; other++) {
			if (other != i && query.relations[other].name == relation.name) {
				label += "#" + to_string(i);
				break;
			}
		}
		relation_labels.push_back(std::move(label));
	}

	// A subset is smaller than its set as a number, so its plans are done first
	vector<vector<reference<const MPFPlanNode>>> set_plans(all_relations + 1);
	for (idx_t i = 0; i < relation_count; i++) {
		Keep(set_plans[MPFSetOf(i)], AddScan(i));
	}
	for (mpf_set_t set = 1; set <= all_relations; set++) {
		if (MPFSetSize(set) == 1) {
			continue;
		}
		// Joins are commutative, so the left side always has the lowest relation
		const auto lowest = set & (~set + 1);
		const auto others = set ^ lowest;
		auto left_others = (others - 1) & others;
		while (true) {
			const auto left_set = lowest | left_others;
			for (auto &left : set_plans[left_set]) {
				for (auto &right : set_plans[set ^ left_set]) {
					// No shared variable would be a cross join
					if (left.get().output_variables & right.get().output_variables) {
						Keep(set_plans[set], AddJoin(left, right));
					}
				}
				if (nodes.size() > MPF_MAX_PLAN_NODES) {
					reason = "more than " + to_string(MPF_MAX_PLAN_NODES) + " plan nodes";
					return false;
				}
			}
			if (left_others == 0) {
				break;
			}
			left_others = (left_others - 1) & others;
		}
		// The aggregate above a join of all relations decides whether it is a MatMul,
		// so those joins are compared as complete plans
		if (set != all_relations) {
			Prune(set_plans[set], false);
		}
	}

	for (auto &plan : set_plans[all_relations]) {
		plans.push_back(AddRoot(plan));
	}
	complete_plans_seen = plans.size();
	Prune(plans, true);
	// Every root is A or O with the groups of the query, and the child of an O is
	// what the A would have, so without the first letter the order is that of
	// mpf_root_aggregate 'keep'
	std::sort(plans.begin(), plans.end(), [](const MPFPlanNode &left, const MPFPlanNode &right) {
		return left.description.compare(1, string::npos, right.description, 1, string::npos) < 0;
	});
	return true;
}

static string MPFNumber(double value) {
	return StringUtil::Format("%.4g", value);
}

void MPFPlanEnumerator::KernelsToString(const MPFPlanNode &node, idx_t plan, idx_t &matmul, string &result) const {
	if (node.is_matmul) {
		const auto features = KernelFeatures(node);
		result += "\n[mpf] kernel of plan " + to_string(plan) + ", matmul " + to_string(matmul++) + " A" +
		          VariablesToString(node.output_variables) + ":";
		for (idx_t k = 0; k < MPF_KERNELS; k++) {
			result += string(k ? "," : "") + " " + MPFCostWeights::KernelName(MPFKernel(k)) + " " +
			          MPFNumber(cost_options.weights.KernelCost(MPFKernel(k), features)) + " ms";
		}
		result += " -> " + string(MPFCostWeights::KernelName(node.kernel)) + ";";
		for (idx_t f = 0; f < MPF_KERNEL_FEATURES; f++) {
			result += " " + string(MPFCostWeights::KernelFeatureName(f)) + "=" + MPFNumber(features[f]);
		}
		KernelsToString(*node.left->left, plan, matmul, result);
		KernelsToString(*node.left->right, plan, matmul, result);
		return;
	}
	if (node.left) {
		KernelsToString(*node.left, plan, matmul, result);
	}
	if (node.right) {
		KernelsToString(*node.right, plan, matmul, result);
	}
}

idx_t MPFPlanEnumerator::Cheapest() const {
	idx_t cheapest = 0;
	for (idx_t i = 1; i < plans.size(); i++) {
		if (plans[i].get().cost < plans[cheapest].get().cost) {
			cheapest = i;
		}
	}
	return cheapest;
}

string MPFPlanEnumerator::ToString(int64_t forced_plan) const {
	const auto plan_count = plans.size();
	string result = "[mpf] plans: " + to_string(plan_count);
	const auto has_forced_plan = forced_plan < 0 || idx_t(forced_plan) < plan_count;
	if (!has_forced_plan) {
		result += ", no plan " + to_string(forced_plan);
	}
	if (cost_options.Prunes()) {
		result += "\n[mpf] pruned with top_k " + to_string(cost_options.top_k) + ", ratio " +
		          MPFNumber(cost_options.ratio) + ": kept " + to_string(subplans_kept) + " of " +
		          to_string(subplans_seen) + " subplans in " + to_string(subplan_classes) + " classes, and " +
		          to_string(plan_count) + " of " + to_string(complete_plans_seen) + " plans";
	}
	if (data_stats) {
		result += "\n" + data_stats->ToString(relation_labels);
	}
	if (!has_forced_plan) {
		return result;
	}
	const auto report_costs = cost_options.mode != MPFCostMode::OFF;
	if (report_costs) {
		result += "\n[mpf] cost weights: " + cost_options.weights.ToString(cost_options.HasKernelModels());
		if (cost_options.HasKernelModels()) {
			result += "\n[mpf] kernel cost: " + string(MPFCostOptions::KernelCostName(cost_options.kernel_cost)) +
			          " (a model per kernel in place of dense_out, spalm_out, lib_products and lib_mn; "
			          "the library still chooses the kernel that runs)";
		}
		// What the estimates start from
		for (idx_t i = 0; i < query.relations.size(); i++) {
			auto &relation = query.relations[i];
			result += "\n[mpf] statistics of " + relation_labels[i] + ": rows " + MPFNumber(relation.cardinality);
			for (idx_t v = 0; v < relation.variables.size(); v++) {
				result += ", v" + to_string(relation.variables[v]) + " " +
				          MPFNumber(relation_distinct_counts[i][relation.variables[v]]);
			}
		}
	}
	for (idx_t i = 0; i < plan_count; i++) {
		if (forced_plan < 0 || idx_t(forced_plan) == i) {
			auto &plan = plans[i].get();
			result += "\n[mpf] plan " + to_string(i) + " (" + to_string(plan.matmul_regions) +
			          " matmuls): " + plan.description;
			if (report_costs) {
				// The features are in millions of rows, as the weights expect
				const auto features = PlanFeatures(plan);
				result += "\n[mpf] cost of plan " + to_string(i) + ": " + MPFNumber(plan.cost) + " ms, rows " +
				          MPFNumber(plan.rows) + ";";
				for (idx_t f = 0; f < MPF_COST_FEATURES; f++) {
					result += " " + string(MPFCostWeights::FeatureName(f)) + "=" + MPFNumber(features[f]);
				}
				if (cost_options.HasKernelModels()) {
					idx_t matmul = 0;
					KernelsToString(plan, i, matmul, result);
				}
			}
		}
	}
	if (report_costs && forced_plan < 0 && plan_count > 0) {
		const auto cheapest = Cheapest();
		result +=
		    "\n[mpf] cheapest: plan " + to_string(cheapest) + " (" + MPFNumber(plans[cheapest].get().cost) + " ms)";
	}
	return result;
}

} // namespace duckdb
