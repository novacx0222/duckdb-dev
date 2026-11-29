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
	//! A rough stand-in for any kernel; SET mpf_kernel_cost replaces it, together with
	//! dense_out and spalm_out, by a model per kernel (MPFKernelFeature).
	LIB_PRODUCTS,
	LIB_MN,
	COUNT
};

static constexpr idx_t MPF_COST_FEATURES = idx_t(MPFCostFeature::COUNT);
using MPFCostFeatures = array<double, MPF_COST_FEATURES>;

//! What the time of a SPALM kernel depends on, per MatMul, in millions of rows except
//! call. Its result, the allocation of it and the output of its rows are part of it.
enum class MPFKernelFeature : uint8_t {
	//! Rows of the join that SPALM replaces
	PRODUCTS,
	//! M * N of a dense result
	MN,
	//! Entries of the result: the rows out
	NNZ,
	//! Rows of both inputs
	INPUT,
	//! 1 per call
	CALL,
	COUNT
};

static constexpr idx_t MPF_KERNEL_FEATURES = idx_t(MPFKernelFeature::COUNT);
using MPFKernelFeatures = array<double, MPF_KERNEL_FEATURES>;

//! The SPALM kernels that the cost model knows, by the result they write: dense
//! (spalm-dense-output-only) or sparse (spalm-only)
enum class MPFKernel : uint8_t { DENSE, SPARSE, COUNT, NONE = COUNT };

static constexpr idx_t MPF_KERNELS = idx_t(MPFKernel::COUNT);

//! SET mpf_cost, which the SPALM extension registers. The costs are always estimated;
//! 'report' prints them, and 'choose' also runs the cheapest plan if none is forced.
enum class MPFCostMode : uint8_t { OFF, REPORT, CHOOSE };

//! SET mpf_kernel_cost: what the cost of a MatMul assumes about its kernel.
//! - V40: dense_out, spalm_out, lib_products and lib_mn, whatever kernel runs;
//! - DENSE, SPARSE: the model of that kernel instead of these four;
//! - MIN: the cheaper of the two models, per MatMul.
//! Only the ranking of the plans uses it: the library still chooses its kernel itself.
enum class MPFKernelCost : uint8_t { V40, DENSE, SPARSE, MIN };

//! The cost of a plan in ms: the sum over its operators of weight * feature.
//! SET mpf_cost_weights = 'name=value, ...' changes some of the weights.
struct MPFCostWeights {
	//! ms per million rows, or per call for n_spalm
	MPFCostFeatures weights;
	//! The model of each kernel, in ms per million rows or per call (d_* and s_*)
	array<MPFKernelFeatures, MPF_KERNELS> kernel_weights;
	//! ms per million rows out of a subplan, for ranking the subplans of a class:
	//! what the parent pays at least to read these rows
	double carry;

	MPFCostWeights();
	//! Throws InvalidInputException for an unknown name or a negative value
	static MPFCostWeights Parse(const string &text);
	static const char *FeatureName(idx_t feature);
	//! d_products, ..., s_call
	static string KernelWeightName(MPFKernel kernel, idx_t feature);
	static const char *KernelFeatureName(idx_t feature);
	static const char *KernelName(MPFKernel kernel);
	//! With kernel models, the four kernel terms of v40 are left out: the models replace them
	double Cost(const MPFCostFeatures &features, bool kernel_models = false) const;
	double KernelCost(MPFKernel kernel, const MPFKernelFeatures &features) const;
	//! The kernel weights only with kernel models, so that v40 prints the same
	string ToString(bool kernel_models = false) const;

private:
	//! Sets d_* or s_*; false for any other name
	static bool SetKernelWeight(MPFCostWeights &weights, const string &name, double value);
};

//! The settings of the cost model, read once per query
struct MPFCostOptions {
	MPFCostMode mode = MPFCostMode::OFF;
	//! SET mpf_top_k: the subplans kept per class of a relation set; 0 keeps all
	idx_t top_k = 0;
	//! SET mpf_cost_ratio: drops the subplans of a class that rank above ratio times
	//! the best one; 0 keeps all
	double ratio = 0;
	MPFKernelCost kernel_cost = MPFKernelCost::V40;
	MPFCostWeights weights;

	static MPFCostOptions Get(ClientContext &context);
	//! Throws InvalidInputException for anything but v40, dense, sparse and min
	static MPFKernelCost ParseKernelCost(const string &text);
	static const char *KernelCostName(MPFKernelCost kernel_cost);
	bool Prunes() const {
		return top_k > 0 || ratio > 0;
	}
	bool HasKernelModels() const {
		return kernel_cost != MPFKernelCost::V40;
	}
	//! The kernel that the cost of a MatMul with these features assumes
	MPFKernel ChooseKernel(const MPFKernelFeatures &features) const;
};

} // namespace duckdb
