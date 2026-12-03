//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/join_order/mpf_plan_enumerator.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/optional_ptr.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/optimizer/join_order/mpf_cost_model.hpp"
#include "duckdb/optimizer/join_order/mpf_data_stats.hpp"
#include "duckdb/optimizer/join_order/mpf_query.hpp"

namespace duckdb {

enum class MPFPlanNodeType : uint8_t { SCAN, JOIN, PROJECT, OMITTED_AGGREGATE, AGGREGATE };

//! A node of a candidate plan. There can be many candidates and only one runs,
//! so these are plain descriptions, not LogicalOperators.
struct MPFPlanNode {
	MPFPlanNodeType type;
	mpf_set_t relations;
	mpf_set_t output_variables;
	//! The output variables that are needed above this node: the query groups by
	//! them, or a relation that is not joined yet has them
	mpf_set_t required_variables;
	//! A Scan has one column per factor, and a Join has the columns of both sides.
	//! A Project or an (omitted) Aggregate computes their product, which is one column.
	idx_t value_columns;
	//! The aggregates in this plan that SPALM can replace, together with the join below
	idx_t matmul_regions;
	//! The sets of variables that the rows of this node differ on, which hints start.
	//! An aggregate makes its groups a key, with or without hints.
	vector<mpf_set_t> unique_keys;
	//! The keys that the aggregates below make, with or without hints. Unlike the keys
	//! of hints, which the user writes, they always hold, so they alone can drop the
	//! aggregate of the query (SET mpf_root_aggregate = 'omit').
	vector<mpf_set_t> aggregate_keys;
	//! The only child of a Project or an (omitted) Aggregate is `left`
	optional_ptr<const MPFPlanNode> left;
	optional_ptr<const MPFPlanNode> right;
	//! Identifies the plan: S(r), J[v0](x y), P[v0,v1](x), A[v0,v1](x) and O[v0,v1](x).
	//! O is an aggregate with one row per group, so only its product is computed.
	string description;
	//! An aggregate that SPALM runs together with the join below (`left`)
	bool is_matmul = false;
	//! Estimated rows out, from the statistics of the relations, or from their data with
	//! SET mpf_stats (MPFDataStats)
	double rows = 1;
	//! Estimated ms of the subplan: its operators, see MPFCostWeights. A MatMul
	//! replaces the hash join below it, so that join counts only its sides.
	double cost = 0;
	//! The kernel that the cost of a MatMul assumes, with SET mpf_kernel_cost; NONE
	//! otherwise. Only the ranking uses it: the library chooses its kernel itself.
	MPFKernel kernel = MPFKernel::NONE;
};

//! Enumerates all plans of an MPF query, based on "Including Group-By in Query
//! Optimization" (Chaudhuri and Shim) and on the CS+ algorithm of "Optimizing
//! MPF Queries". Every node gets an estimated cost. By default every plan of a
//! relation set is kept; SET mpf_top_k and mpf_cost_ratio prune them per class.
//!
//! A class is the subplans of a relation set with the same output variables and the
//! same unique keys. A parent can use any of them in the same way: the same joins
//! and MatMuls are possible above, and an aggregate above can be omitted for all or
//! for none. So whether a subplan has aggregated is part of its class: an aggregate
//! drops variables (and row numbers) and makes its groups a key. What else differs
//! within a class is the cost and the rows, which the rank combines. With
//! root_aggregate OMIT, the keys of the aggregates below are part of the class too.
//!
//! The root of a plan is the aggregate of the query, or with root_aggregate OMIT, an
//! O when the aggregates below already make the rows differ on the groups: all the
//! variables that are summed out are summed out below, and the last joins only match
//! rows one to one, so every group has one row.
class MPFPlanEnumerator {
public:
	//! With data_stats, the estimates come from the data of the relations (SET mpf_stats)
	MPFPlanEnumerator(const MPFQuery &query, MPFPlannerType planner, MPFCostOptions cost_options = MPFCostOptions(),
	                  unique_ptr<MPFDataStats> data_stats = nullptr,
	                  MPFRootAggregate root_aggregate = MPFRootAggregate::OMIT);

	//! Returns false and sets `reason` if the query has too many plans to keep
	bool Solve(string &reason);
	//! The complete plans, sorted by description, so that a query always gets the
	//! same numbering. An O root sorts like the A it replaces, so a plan has the same
	//! number with mpf_root_aggregate 'keep' and 'omit'.
	const vector<reference<const MPFPlanNode>> &Plans() const {
		return plans;
	}
	//! The plans as text; only the forced one, unless forced_plan is negative
	string ToString(int64_t forced_plan) const;
	//! The index in Plans() of the plan with the lowest cost
	idx_t Cheapest() const;
	//! The features of a whole plan, which its cost weighs
	MPFCostFeatures PlanFeatures(const MPFPlanNode &plan) const;
	const MPFCostOptions &CostOptions() const {
		return cost_options;
	}

private:
	const MPFPlanNode &AddNode(MPFPlanNodeType type, mpf_set_t relations, mpf_set_t output_variables,
	                           idx_t value_columns, idx_t matmul_regions, optional_ptr<const MPFPlanNode> left,
	                           optional_ptr<const MPFPlanNode> right, string description, vector<mpf_set_t> unique_keys,
	                           vector<mpf_set_t> aggregate_keys, bool is_matmul = false);
	const MPFPlanNode &AddScan(idx_t relation_id);
	const MPFPlanNode &AddJoin(const MPFPlanNode &left, const MPFPlanNode &right);
	const MPFPlanNode &AddProject(MPFPlanNodeType type, const string &name, const MPFPlanNode &child);
	const MPFPlanNode &AddAggregate(const MPFPlanNode &child);
	//! Adds the aggregate above `child`; if it is not the root of a plan, and the rows
	//! of the child differ on the groups, only its product remains
	const MPFPlanNode &AddAggregateOrOmit(const MPFPlanNode &child);
	//! The root above a join of all relations: the aggregate of the query, or an O if
	//! root_aggregate is OMIT and the aggregate keys of the child are in the groups
	const MPFPlanNode &AddRoot(const MPFPlanNode &child);
	//! A side of a MatMul must have one value column
	const MPFPlanNode &ProjectValues(const MPFPlanNode &side);
	//! Keeps a node of the relation set, and the aggregate above it if there can be one
	void Keep(vector<reference<const MPFPlanNode>> &set_plans, const MPFPlanNode &node);
	bool CanPushDownAggregate(const MPFPlanNode &node) const;
	//! Whether SPALM can replace an aggregate grouping by `groups` above the node
	bool IsMatMul(mpf_set_t groups, const MPFPlanNode &node) const;
	string VariablesToString(mpf_set_t variables) const;

	//! The estimated distinct values of a variable of the node
	double DistinctCount(const MPFPlanNode &node, idx_t variable) const;
	//! The estimated distinct tuples of the node on some of its output variables
	double DistinctTuples(const MPFPlanNode &node, mpf_set_t variables) const;
	//! Sets rows and cost, once the children have theirs
	void Estimate(MPFPlanNode &node) const;
	//! The rows from the statistics of the join order optimizer
	void EstimateRows(MPFPlanNode &node) const;
	//! What the operator of the node does, without its children
	void AddOwnFeatures(const MPFPlanNode &node, MPFCostFeatures &features) const;
	//! M * N of the dense result of a MatMul
	double MatMulCells(const MPFPlanNode &node) const;
	//! What the kernel time of a MatMul depends on
	MPFKernelFeatures KernelFeatures(const MPFPlanNode &node) const;
	//! One line per MatMul of the plan, from the root down: the cost of each kernel model
	void KernelsToString(const MPFPlanNode &node, idx_t plan, idx_t &matmul, string &result) const;
	void AddPlanFeatures(const MPFPlanNode &node, MPFCostFeatures &features) const;
	//! The cost, and what a parent pays at least for the rows (not for a complete plan)
	double Rank(const MPFPlanNode &node, bool is_complete) const;
	//! Keeps the mpf_top_k best subplans of each class, within mpf_cost_ratio of the best
	void Prune(vector<reference<const MPFPlanNode>> &set_plans, bool is_complete);

private:
	const MPFQuery &query;
	MPFPlannerType planner;
	MPFCostOptions cost_options;
	unique_ptr<MPFDataStats> data_stats;
	MPFRootAggregate root_aggregate;
	mpf_set_t all_relations = 0;
	//! The variables of the GROUP BY
	mpf_set_t query_variables = 0;
	//! The relations that have a factor of the product
	mpf_set_t measure_relations = 0;
	//! The variables that SPALM can read as coordinates
	mpf_set_t integer_variables = 0;
	//! The relations that SPALM cannot read, see MPFRelation::can_add_null_groups
	mpf_set_t null_group_relations = 0;
	//! The variables of each relation
	vector<mpf_set_t> relation_variables;
	//! The relation names in descriptions, which are unique unlike the names of a self join
	vector<string> relation_labels;
	//! The distinct values of each variable in each relation, 0 if it does not have it
	vector<vector<double>> relation_distinct_counts;
	vector<unique_ptr<MPFPlanNode>> nodes;
	vector<reference<const MPFPlanNode>> plans;
	//! What the pruning did, for the report
	idx_t subplans_seen = 0;
	idx_t subplans_kept = 0;
	idx_t subplan_classes = 0;
	idx_t complete_plans_seen = 0;
};

} // namespace duckdb
