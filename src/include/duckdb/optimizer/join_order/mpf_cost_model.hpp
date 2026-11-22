//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/join_order/mpf_cost_model.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/array.hpp"
#include "duckdb/common/common.hpp"

namespace duckdb {

class ClientContext;

//! What the operators of a candidate plan do, in millions of rows, except n_spalm
//! (SPALM calls). The names are the ones of SET mpf_cost_weights.
enum class MPFCostFeature : uint8_t {
	//! Rows out of a table scan
	SCAN,
	//! Rows into a projection that multiplies the values, or into an omitted aggregate
	PROJ,
	//! Rows into and groups out of a hash aggregate
	GB_IN,
	GB_OUT,
	//! A hash join: rows of the larger side, of the smaller side (the build), and out
	PROBE,
	BUILD,
	JOIN_OUT,
	//! SPALM: rows of both inputs, repeated coordinates that it merges, M * N of its
	//! dense result, rows out, calls
	SPALM_IN,
	DUPS,
	DENSE_OUT,
	SPALM_OUT,
	N_SPALM,
	//! The kernel: products (rows of the join that SPALM replaces), and M * N again.
	//! A rough stand-in until the kernel time model of the extension is used.
	LIB_PRODUCTS,
	LIB_MN,
	COUNT
};

static constexpr idx_t MPF_COST_FEATURES = idx_t(MPFCostFeature::COUNT);
using MPFCostFeatures = array<double, MPF_COST_FEATURES>;

//! SET mpf_cost, which the SPALM extension registers. The costs are always estimated;
//! 'report' prints them, and 'choose' also runs the cheapest plan if none is forced.
enum class MPFCostMode : uint8_t { OFF, REPORT, CHOOSE };

//! The cost of a plan in ms: the sum over its operators of weight * feature.
//! SET mpf_cost_weights = 'name=value, ...' changes some of the weights.
struct MPFCostWeights {
	//! ms per million rows, or per call for n_spalm
	MPFCostFeatures weights;
	//! ms per million rows out of a subplan, for ranking the subplans of a class:
	//! what the parent pays at least to read these rows
	double carry;

	MPFCostWeights();
	//! Throws InvalidInputException for an unknown name or a negative value
	static MPFCostWeights Parse(const string &text);
	static const char *FeatureName(idx_t feature);
	double Cost(const MPFCostFeatures &features) const;
	string ToString() const;
};

//! The settings of the cost model, read once per query
struct MPFCostOptions {
	MPFCostMode mode = MPFCostMode::OFF;
	//! SET mpf_top_k: the subplans kept per class of a relation set; 0 keeps all
	idx_t top_k = 0;
	//! SET mpf_cost_ratio: drops the subplans of a class that rank above ratio times
	//! the best one; 0 keeps all
	double ratio = 0;
	MPFCostWeights weights;

	static MPFCostOptions Get(ClientContext &context);
	bool Prunes() const {
		return top_k > 0 || ratio > 0;
	}
};

} // namespace duckdb
