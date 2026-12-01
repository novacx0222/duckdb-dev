//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/join_order/mpf_data_stats.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/array.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/map.hpp"
#include "duckdb/common/random_engine.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/optimizer/join_order/mpf_query.hpp"

namespace duckdb {

class ClientContext;
class DataTable;
class DuckTransaction;
class MPFWorkers;
struct MPFPlanNode;
struct StorageIndex;

//! SET mpf_stats, which the SPALM extension registers: where the sizes that the MPF cost
//! model weighs come from.
//! - OFF: the statistics of the join order optimizer (rows, sampled distinct counts), as in v41;
//! - PAIRS: from the data, per table only: exact rows of a join of two tables, exact distinct
//!   values of each column, and the formulas of OFF on these for everything else;
//! - FULL: from the data of the chain: exact paths through each piece (the rows of joins
//!   that do not aggregate), exact M and N, and the distinct pairs of each piece (the rows of
//!   an aggregate or MatMul) from a sample;
//! - AUTO: FULL when its predicted time is at most `max_ms` (or, with a `gate`, at most that
//!   times the estimated cost of the cheapest plan by OFF), else OFF. The prediction needs
//!   only the rows of the tables, so OFF plans only for the gate.
//! Only for a chain of tables (MPFDataStats::IsChain); any other query keeps OFF. The plan
//! that runs stays the chosen one: nothing here runs at execution.
enum class MPFStatsLevel : uint8_t { OFF, PAIRS, FULL, AUTO };

//! SET mpf_stats and SET mpf_stats_options = 'name=value, ...'
struct MPFStatsOptions {
	MPFStatsLevel level = MPFStatsLevel::OFF;
	//! FULL, per piece: rows of its first end drawn at random, rows with the most paths that
	//! are always expanded, and the elements that the expansions may touch (planstats s64)
	idx_t sample = 64;
	idx_t heavy = 16;
	idx_t budget = 65536;
	//! AUTO: FULL if the predicted ms (at ns per element) <= max_ms, or <= gate * the cheapest
	//! plan's cost by OFF (gate 0: no plans by OFF)
	double max_ms = 50;
	double gate = 0;
	double ns = 2;
	//! Threads that read the tables and compute the paths: 0 those of DuckDB when the tables
	//! have enough rows, else one
	idx_t threads = 0;
	//! The distinct (row, col) pairs of a table: 0 exact only when the table is sorted by them
	//! (free), else its rows (SPALM needs tables without repeated pairs); 1 always exact
	idx_t exact_distinct = 0;
	//! Of the random draws, so that a query always gets the same estimates
	uint64_t seed = 0;

	static MPFStatsOptions Get(ClientContext &context);
	//! Throws InvalidInputException for anything but off, pairs, full and auto
	static MPFStatsLevel ParseLevel(const string &text);
	static const char *LevelName(MPFStatsLevel level);
	//! Sets the options named in `text` ('sample=64, budget=65536'); throws
	//! InvalidInputException for an unknown name or a value out of range
	static void ParseOptions(const string &text, MPFStatsOptions &options);
	string ToString() const;
};

//! Statistics from the data of a matrix chain: every relation is a table with two INTEGER
//! key columns, each a variable of the query; consecutive relations share one variable.
//! A node of a plan covers a piece of the chain (consecutive relations), and the estimates
//! follow notes/kernel-cost-1129/planstats.py:
//! - paths: the rows of the un-aggregated join of a piece, exact, from count vectors per
//!   value of an end (one pass over a table per piece, sharing the shorter pieces);
//! - support: the distinct (first end, last end) pairs of a piece, the rows of an aggregate
//!   over it whatever aggregated below. Exact for one table; otherwise the rows with the
//!   most paths are expanded exactly (a quarter of the budget, balls into bins beyond), then
//!   rows drawn at random until the budget is used, scaled to all rows;
//! - a join over aggregated children: their rows times paths(node) / (paths(left) *
//!   paths(right)), the exact selectivity of the join on the paths.
//! The per-table part (the columns, their degree vectors, distinct pairs and indexes) does
//! not depend on the query and could be cached, like ANALYZE; it is timed apart.
//! FULL computes the paths through every piece up front (the planner asks for all of them),
//! by piece length, each a pass over an end table along its index (a sparse matrix times a
//! vector), in parallel; the degree vectors come with the scan, and an index on a column by
//! which the table is sorted is the table itself.
class MPFDataStats {
public:
	//! Whether the query is a chain of tables that the statistics can read; `reason` if not
	static bool IsChain(const MPFQuery &query, string &reason);
	//! The elements that FULL touches at most, from the rows of the relations, for AUTO:
	//! `table` the per-table part, `query` the paths and the samples
	static void PredictElements(const MPFQuery &query, const MPFStatsOptions &options, double &table,
	                            double &query_part);
	//! Reads the tables (level PAIRS or FULL). Null and `reason` if a key is NULL or
	//! negative, or the keys are too sparse for arrays of their values.
	static unique_ptr<MPFDataStats> TryLoad(ClientContext &context, const MPFQuery &query, MPFStatsLevel level,
	                                        const MPFStatsOptions &options, string &reason);

	MPFStatsLevel Level() const {
		return level;
	}
	//! The rows of a node, once its children have theirs (at least 1)
	double Rows(const MPFPlanNode &node);
	//! The distinct tuples of a node on some of its variables, at most its rows
	double Distinct(const MPFPlanNode &node, mpf_set_t variables);
	//! M * N of the dense result of a MatMul: the values of its row and column with a path
	double Cells(const MPFPlanNode &matmul);
	//! The statistics of each table, and the work and time of each part
	string ToString(const vector<string> &relation_labels) const;

private:
	MPFDataStats(const MPFQuery &query, MPFStatsLevel level, const MPFStatsOptions &options);

	//! The CSR of a table on one of its columns: the other column's values per key value,
	//! in `own` or, when the table is sorted by that column, its other column
	struct Index {
		vector<idx_t> offsets;
		vector<int32_t> own;
		const int32_t *other = nullptr;
	};
	//! How the distinct pairs of a table were found
	enum class DistinctSource : uint8_t { NONE, SORTED, EXACT, ROWS };
	//! A step of a walk through a piece: the relation, the variable in and the one out
	struct Step {
		idx_t relation;
		idx_t in;
		idx_t out;
		const Index *index;
		const vector<double> *paths_to_end;
	};

	//! Reads relation r into its columns and counts their values (on any thread)
	bool ScanRelation(ClientContext &context, DuckTransaction &transaction, DataTable &storage,
	                  const vector<StorageIndex> &storage_ids, idx_t r, idx_t value_limit, string &reason);
	//! The indexes and paths that FULL walks, up front and in parallel
	void BuildIndexes(MPFWorkers &workers);
	void ComputeMarginals(MPFWorkers &workers);
	void BuildIndex(idx_t relation, idx_t slot, Index &index) const;

	idx_t Slot(idx_t relation, idx_t variable) const;
	//! The piece of the chain (first and last position) that the relations are
	void ToPiece(mpf_set_t relations, idx_t &lo, idx_t &hi) const;
	idx_t BaseRelation(const MPFPlanNode &node) const;

	// Per table
	const vector<double> &Degrees(idx_t relation, idx_t variable);
	double BaseValues(idx_t relation, idx_t variable);
	double BaseDistinct(idx_t relation);
	const Index &GetIndex(idx_t relation, idx_t variable);
	//! A mark per value of a variable, and a new mark: the values reached since that mark
	vector<uint32_t> &Marks(idx_t variable);
	uint32_t NextMark();

	// Paths: side 0 is the end var_at[lo], side 1 the end var_at[hi + 1]
	const vector<double> &Marginal(idx_t lo, idx_t hi, idx_t side);
	double Paths(idx_t lo, idx_t hi);
	double Values(idx_t lo, idx_t hi, idx_t variable);
	double Support(mpf_set_t relations, mpf_set_t variables);
	double Sampled(idx_t lo, idx_t hi, idx_t first, idx_t last);
	bool Expand(const vector<Step> &steps, int32_t start, int64_t cap, int64_t &used, idx_t &step,
	            vector<int32_t> &front, vector<int32_t> &next);

	// PAIRS
	double ValuesInNode(const MPFPlanNode &node, idx_t variable);
	double DistinctPairs(const MPFPlanNode &node, mpf_set_t variables);

private:
	MPFStatsLevel level;
	MPFStatsOptions options;
	//! The variables of the query, without row numbers
	mpf_set_t query_variable_set = 0;
	idx_t relation_count;
	//! The chain: the relation at each position, and the variables between them
	//! (var_at[p] is shared by the relations at p - 1 and p; var_at[0] and var_at[n] are the ends)
	vector<idx_t> rel_at;
	vector<idx_t> var_at;
	vector<idx_t> position;
	//! Per relation: its name, its two variables and their columns
	vector<string> relation_names;
	vector<array<idx_t, 2>> relation_variables;
	vector<array<vector<int32_t>, 2>> columns;
	vector<idx_t> rows;
	//! Per relation and column: how often each value occurs, and whether the column is sorted
	vector<array<vector<uint32_t>, 2>> counts;
	vector<array<bool, 2>> sorted;
	//! Per relation: whether it is sorted by (column 0, column 1) or (column 1, column 0), and
	//! the rows equal to the one before (the repeated pairs, when it is)
	vector<bool> pair_sorted;
	vector<idx_t> adjacent_repeats;
	vector<DistinctSource> distinct_source;
	//! The threads that FULL uses
	idx_t threads = 1;
	//! Per variable: its largest value + 1 (at least 1)
	vector<idx_t> domain;

	// Caches
	vector<array<vector<double>, 2>> degrees;
	vector<array<double, 2>> base_values;
	vector<double> base_distinct;
	vector<array<unique_ptr<Index>, 2>> indexes;
	unordered_map<idx_t, vector<double>> marginals;
	unordered_map<idx_t, double> piece_paths;
	unordered_map<idx_t, double> values;
	map<pair<mpf_set_t, mpf_set_t>, double> supports;
	//! Marks of the values reached per variable, see Expand
	vector<vector<uint32_t>> marks;
	uint32_t mark = 0;
	RandomEngine random;

public:
	//! Elements touched and ms: reading the tables, the per-table part, the paths, the samples
	double scan_ms = 0;
	double table_elements = 0, table_ms = 0;
	double paths_elements = 0, paths_ms = 0;
	double sample_elements = 0, sample_ms = 0;
	idx_t sampled_pieces = 0;
};

} // namespace duckdb
