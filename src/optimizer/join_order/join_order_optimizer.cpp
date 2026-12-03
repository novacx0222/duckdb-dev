#include "duckdb/optimizer/join_order/join_order_optimizer.hpp"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/pair.hpp"
#include "duckdb/common/printer.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/optimizer/join_order/cost_model.hpp"
#include "duckdb/optimizer/join_order/mpf_data_stats.hpp"
#include "duckdb/optimizer/join_order/mpf_hints.hpp"
#include "duckdb/optimizer/join_order/mpf_plan_builder.hpp"
#include "duckdb/optimizer/join_order/mpf_plan_enumerator.hpp"
#include "duckdb/optimizer/join_order/mpf_query.hpp"
#include "duckdb/optimizer/join_order/plan_enumerator.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/expression/list.hpp"
#include "duckdb/planner/operator/list.hpp"
#include "duckdb/main/settings.hpp"

namespace duckdb {

JoinOrderOptimizer::JoinOrderOptimizer(Optimizer &optimizer)
    : optimizer(optimizer), context(optimizer.context), query_graph_manager(context), depth(1),
      mpf_omitted_aggregates(make_shared_ptr<vector<reference<LogicalAggregate>>>()) {
}

JoinOrderOptimizer JoinOrderOptimizer::CreateChildOptimizer() {
	JoinOrderOptimizer child_optimizer(optimizer);
	child_optimizer.materialized_cte_stats = materialized_cte_stats;
	child_optimizer.delim_scan_stats = delim_scan_stats;
	child_optimizer.depth = depth + 1;
	child_optimizer.recursive_cte_indexes = recursive_cte_indexes;
	child_optimizer.mpf_omitted_aggregates = mpf_omitted_aggregates;
	return child_optimizer;
}

unique_ptr<LogicalOperator> JoinOrderOptimizer::Optimize(unique_ptr<LogicalOperator> plan,
                                                         optional_ptr<RelationStats> stats) {
	auto max_expression_depth = Settings::Get<MaxExpressionDepthSetting>(query_graph_manager.context);
	if (depth > max_expression_depth) {
		// Very deep plans will eventually consume quite some stack space
		// Returning the current plan is always a valid choice
		return plan;
	}

	// make sure query graph manager has not extracted a relation graph already
	LogicalOperator *op = plan.get();

	// extract the relations that go into the hyper graph.
	// We optimize the children of any non-reorderable operations we come across.
	bool reorderable = query_graph_manager.Build(*this, *op);
	unique_ptr<MPFQuery> mpf_query;
	unique_ptr<MPFPlanEnumerator> mpf_enumerator;
	optional_ptr<const MPFPlanNode> mpf_plan;
	if (mpf_aggregate && MPFQuery::GetPlanner(context) != MPFPlannerType::OFF) {
		mpf_plan = ChooseMPFPlan(reorderable, mpf_query, mpf_enumerator);
	}

	// get relation_stats here since the reconstruction process will move all relations.
	auto relation_stats = query_graph_manager.relation_manager.GetRelationStats();
	unique_ptr<LogicalOperator> new_logical_plan = nullptr;

	if (mpf_plan) {
		new_logical_plan =
		    query_graph_manager.ReconstructMPF(std::move(plan), optimizer, *mpf_query, *mpf_plan, *mpf_aggregate);
		if (mpf_plan->type == MPFPlanNodeType::OMITTED_AGGREGATE) {
			mpf_omitted_aggregates->push_back(*mpf_aggregate);
		}
	} else if (reorderable) {
		// query graph now has filters and relations
		auto cost_model = CostModel(query_graph_manager);

		// Initialize a plan enumerator.
		auto plan_enumerator =
		    PlanEnumerator(query_graph_manager, cost_model, query_graph_manager.GetQueryGraphEdges());

		// Initialize the leaf/single node plans
		plan_enumerator.InitLeafPlans();
		plan_enumerator.SolveJoinOrder();
		// now reconstruct a logical plan from the query graph plan
		query_graph_manager.plans = &plan_enumerator.GetPlans();

		new_logical_plan = query_graph_manager.Reconstruct(std::move(plan));
	} else {
		new_logical_plan = std::move(plan);
		if (relation_stats.size() == 1) {
			new_logical_plan->estimated_cardinality = relation_stats.at(0).cardinality;
			new_logical_plan->has_estimated_cardinality = true;
		}
	}

	// Propagate up a stats object from the top of the new_logical_plan if stats exist.
	if (stats) {
		auto cardinality = new_logical_plan->EstimateCardinality(context);
		auto bindings = new_logical_plan->GetColumnBindings();
		auto new_stats = RelationStatisticsHelper::CombineStatsOfReorderableOperator(bindings, relation_stats);
		new_stats.cardinality = cardinality;
		RelationStatisticsHelper::CopyRelationStats(*stats, new_stats);
	} else {
		// starts recursively setting cardinality
		new_logical_plan->EstimateCardinality(context);
	}

	if (new_logical_plan->type == LogicalOperatorType::LOGICAL_EXPLAIN) {
		new_logical_plan->SetEstimatedCardinality(3);
	}

	if (depth == 1 && !mpf_omitted_aggregates->empty()) {
		// Only the first optimizer has the whole plan, with the operators that read the aggregates
		new_logical_plan =
		    MPFPlanBuilder::RemoveOmittedAggregates(std::move(new_logical_plan), *mpf_omitted_aggregates);
		mpf_omitted_aggregates->clear();
	}
	return new_logical_plan;
}

//! SET mpf_stats: the statistics from the data of the relations, or null for those of the
//! join order optimizer. AUTO compares the predicted time of FULL with max_ms, and only if it
//! is more and there is a gate, with the cheapest plan by OFF.
static unique_ptr<MPFDataStats> LoadMPFDataStats(ClientContext &context, const MPFQuery &query, MPFPlannerType planner,
                                                 const MPFCostOptions &cost_options, const MPFStatsOptions &options) {
	string reason;
	if (!MPFDataStats::IsChain(query, reason)) {
		Printer::Print("[mpf] data statistics: off (" + reason + ")");
		return nullptr;
	}
	auto level = options.level;
	if (level == MPFStatsLevel::AUTO) {
		double table, query_part;
		MPFDataStats::PredictElements(query, options, table, query_part);
		const auto predicted = (table + query_part) * options.ns / 1e6;
		auto use_full = predicted <= options.max_ms;
		auto why = StringUtil::Format("%s %g ms", use_full ? "<=" : ">", options.max_ms);
		if (!use_full && options.gate > 0) {
			MPFPlanEnumerator enumerator(query, planner, cost_options, nullptr, MPFQuery::GetRootAggregate(context));
			if (enumerator.Solve(reason) && !enumerator.Plans().empty()) {
				const auto cheapest = enumerator.Plans()[enumerator.Cheapest()].get().cost;
				use_full = predicted <= options.gate * cheapest;
				why += StringUtil::Format(", %s %g x %.4g ms, the cheapest plan by off", use_full ? "<=" : ">",
				                          options.gate, cheapest);
			} else {
				why += ", no plans by off";
			}
		}
		Printer::Print(StringUtil::Format("[mpf] data statistics: auto -> %s (predicted %.4g ms for %.4g + %.4g "
		                                  "elements %s)",
		                                  use_full ? "full" : "off", predicted, table, query_part, why));
		if (!use_full) {
			return nullptr;
		}
		level = MPFStatsLevel::FULL;
	}
	auto stats = MPFDataStats::TryLoad(context, query, level, options, reason);
	if (!stats) {
		Printer::Print("[mpf] data statistics: off (" + reason + ")");
	}
	return stats;
}

optional_ptr<const MPFPlanNode> JoinOrderOptimizer::ChooseMPFPlan(bool reorderable, unique_ptr<MPFQuery> &query,
                                                                  unique_ptr<MPFPlanEnumerator> &enumerator) {
	// Before anything else: a table of a hint can be gone since SET mpf_hints
	const auto hints = MPFHints::Get(context);
	if (!reorderable) {
		Printer::Print("[mpf] rejected: no join graph");
		return nullptr;
	}
	string reason;
	query = MPFQuery::TryBuild(*mpf_aggregate, query_graph_manager, hints, reason);
	if (!query) {
		Printer::Print("[mpf] rejected: " + reason);
		return nullptr;
	}
	Printer::Print(query->ToString());
	const auto planner = MPFQuery::GetPlanner(context);
	const auto cost_options = MPFCostOptions::Get(context);
	const auto stats_options = MPFStatsOptions::Get(context);
	unique_ptr<MPFDataStats> data_stats;
	if (stats_options.level != MPFStatsLevel::OFF) {
		data_stats = LoadMPFDataStats(context, *query, planner, cost_options, stats_options);
	}
	enumerator = make_uniq<MPFPlanEnumerator>(*query, planner, cost_options, std::move(data_stats),
	                                          MPFQuery::GetRootAggregate(context));
	if (!enumerator->Solve(reason)) {
		Printer::Print("[mpf] not enumerated: " + reason);
		return nullptr;
	}
	const auto forced_plan = MPFQuery::GetForcedPlan(context);
	Printer::Print(enumerator->ToString(forced_plan));
	auto &plans = enumerator->Plans();
	if (forced_plan < 0 && enumerator->CostOptions().mode == MPFCostMode::CHOOSE && !plans.empty()) {
		const auto cheapest = enumerator->Cheapest();
		Printer::Print("[mpf] chosen by cost: plan " + to_string(cheapest));
		return plans[cheapest].get();
	}
	if (forced_plan < 0 || idx_t(forced_plan) >= plans.size()) {
		return nullptr;
	}
	return plans[idx_t(forced_plan)].get();
}

void JoinOrderOptimizer::AddMaterializedCTEStats(idx_t index, RelationStats &&stats) {
	materialized_cte_stats.emplace(index, std::move(stats));
}

RelationStats JoinOrderOptimizer::GetMaterializedCTEStats(idx_t index) {
	auto it = materialized_cte_stats.find(index);
	if (it == materialized_cte_stats.end()) {
		throw InternalException("Unable to find materialized CTE stats with index %llu", index);
	}
	return it->second;
}

void JoinOrderOptimizer::AddDelimScanStats(RelationStats &stats) {
	delim_scan_stats = &stats;
}

RelationStats JoinOrderOptimizer::GetDelimScanStats() {
	if (!delim_scan_stats) {
		throw InternalException("Unable to find delim scan stats!");
	}
	return *delim_scan_stats;
}

} // namespace duckdb
