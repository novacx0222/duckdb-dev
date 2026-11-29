#include "duckdb/optimizer/join_order/mpf_cost_model.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>

namespace duckdb {

struct MPFCostDefault {
	const char *name;
	double weight;
};

//! Placeholders in ms per million rows, near what the RST and chain runs of m4 give
//! (30 threads on the 8488C). The per-operator calibration replaces them.
static constexpr MPFCostDefault MPF_COST_DEFAULTS[MPF_COST_FEATURES] = {
    {"scan", 0.5},       {"proj", 0.3},     {"gb_in", 1.0},           {"gb_out", 5.0}, {"probe", 1.0},
    {"build", 3.0},      {"join_out", 1.0}, {"spalm_in", 2.0},        {"dups", 5.0},   {"dense_out", 0.1},
    {"spalm_out", 0.15}, {"n_spalm", 10.0}, {"lib_products", 0.0017}, {"lib_mn", 0.14}};
static constexpr const char *MPF_COST_CARRY = "carry";
static constexpr double MPF_COST_CARRY_DEFAULT = 2.0;

//! The v40 terms that a kernel model replaces
static bool MPFIsKernelTerm(idx_t feature) {
	switch (MPFCostFeature(feature)) {
	case MPFCostFeature::DENSE_OUT:
	case MPFCostFeature::SPALM_OUT:
	case MPFCostFeature::LIB_PRODUCTS:
	case MPFCostFeature::LIB_MN:
		return true;
	default:
		return false;
	}
}

static constexpr const char *MPF_KERNEL_FEATURE_NAMES[MPF_KERNEL_FEATURES] = {"products", "mn", "nnz", "input", "call"};
static constexpr const char *MPF_KERNEL_NAMES[MPF_KERNELS] = {"dense", "sparse"};
//! The prefix of the weights of a kernel in SET mpf_cost_weights
static constexpr const char *MPF_KERNEL_PREFIXES[MPF_KERNELS] = {"d_", "s_"};
//! Placeholders, fitted on the SuiteSparse chains of v40-five-1123 (A A^T A and
//! A A^T A A^T, 30 threads on the 8488C): ms per million rows, and per call. The
//! measured time is that of library-call, result-allocate-zero, output and
//! wrapper-deallocate with spalm-dense-output-only and spalm-only, against the
//! estimated features. On the synthetic tables both kernels take about as long.
static constexpr double MPF_KERNEL_DEFAULTS[MPF_KERNELS][MPF_KERNEL_FEATURES] = {{8.0e-5, 0.228, 0.126, 0.078, 1.62},
                                                                                 {1.5e-4, 0.0044, 0.028, 0.062, 2.95}};

MPFCostWeights::MPFCostWeights() : carry(MPF_COST_CARRY_DEFAULT) {
	for (idx_t i = 0; i < MPF_COST_FEATURES; i++) {
		weights[i] = MPF_COST_DEFAULTS[i].weight;
	}
	for (idx_t k = 0; k < MPF_KERNELS; k++) {
		for (idx_t i = 0; i < MPF_KERNEL_FEATURES; i++) {
			kernel_weights[k][i] = MPF_KERNEL_DEFAULTS[k][i];
		}
	}
}

const char *MPFCostWeights::FeatureName(idx_t feature) {
	return MPF_COST_DEFAULTS[feature].name;
}

const char *MPFCostWeights::KernelFeatureName(idx_t feature) {
	return MPF_KERNEL_FEATURE_NAMES[feature];
}

const char *MPFCostWeights::KernelName(MPFKernel kernel) {
	return kernel == MPFKernel::NONE ? "none" : MPF_KERNEL_NAMES[idx_t(kernel)];
}

string MPFCostWeights::KernelWeightName(MPFKernel kernel, idx_t feature) {
	return string(MPF_KERNEL_PREFIXES[idx_t(kernel)]) + MPF_KERNEL_FEATURE_NAMES[feature];
}

double MPFCostWeights::Cost(const MPFCostFeatures &features, bool kernel_models) const {
	double cost = 0;
	for (idx_t i = 0; i < MPF_COST_FEATURES; i++) {
		if (!(kernel_models && MPFIsKernelTerm(i))) {
			cost += weights[i] * features[i];
		}
	}
	return cost;
}

double MPFCostWeights::KernelCost(MPFKernel kernel, const MPFKernelFeatures &features) const {
	D_ASSERT(kernel != MPFKernel::NONE);
	double cost = 0;
	for (idx_t i = 0; i < MPF_KERNEL_FEATURES; i++) {
		cost += kernel_weights[idx_t(kernel)][i] * features[i];
	}
	return cost;
}

MPFCostWeights MPFCostWeights::Parse(const string &text) {
	MPFCostWeights result;
	for (auto &item : StringUtil::Split(text, ',')) {
		auto entry = item;
		StringUtil::Trim(entry);
		if (entry.empty()) {
			continue;
		}
		const auto equals = entry.find('=');
		if (equals == string::npos) {
			throw InvalidInputException("mpf_cost_weights: expected name=value, got '%s'", entry);
		}
		auto name = StringUtil::Lower(entry.substr(0, equals));
		auto value_text = entry.substr(equals + 1);
		StringUtil::Trim(name);
		StringUtil::Trim(value_text);
		errno = 0;
		char *end = nullptr;
		const auto value = std::strtod(value_text.c_str(), &end);
		if (value_text.empty() || *end != '\0' || errno != 0 || !std::isfinite(value) || value < 0) {
			throw InvalidInputException("mpf_cost_weights: %s must be a number >= 0, got '%s'", name, value_text);
		}
		if (name == MPF_COST_CARRY) {
			result.carry = value;
			continue;
		}
		if (SetKernelWeight(result, name, value)) {
			continue;
		}
		idx_t feature = 0;
		while (feature < MPF_COST_FEATURES && name != MPF_COST_DEFAULTS[feature].name) {
			feature++;
		}
		if (feature == MPF_COST_FEATURES) {
			vector<string> names;
			for (auto &weight : MPF_COST_DEFAULTS) {
				names.push_back(weight.name);
			}
			for (idx_t k = 0; k < MPF_KERNELS; k++) {
				for (idx_t i = 0; i < MPF_KERNEL_FEATURES; i++) {
					names.push_back(KernelWeightName(MPFKernel(k), i));
				}
			}
			names.push_back(MPF_COST_CARRY);
			throw InvalidInputException("mpf_cost_weights: unknown name '%s' (known: %s)", name,
			                            StringUtil::Join(names, ", "));
		}
		result.weights[feature] = value;
	}
	return result;
}

bool MPFCostWeights::SetKernelWeight(MPFCostWeights &weights, const string &name, double value) {
	for (idx_t k = 0; k < MPF_KERNELS; k++) {
		for (idx_t i = 0; i < MPF_KERNEL_FEATURES; i++) {
			if (name == KernelWeightName(MPFKernel(k), i)) {
				weights.kernel_weights[k][i] = value;
				return true;
			}
		}
	}
	return false;
}

string MPFCostWeights::ToString(bool kernel_models) const {
	vector<string> items;
	for (idx_t i = 0; i < MPF_COST_FEATURES; i++) {
		items.push_back(StringUtil::Format("%s=%g", FeatureName(i), weights[i]));
	}
	if (kernel_models) {
		for (idx_t k = 0; k < MPF_KERNELS; k++) {
			for (idx_t i = 0; i < MPF_KERNEL_FEATURES; i++) {
				items.push_back(StringUtil::Format("%s=%g", KernelWeightName(MPFKernel(k), i), kernel_weights[k][i]));
			}
		}
	}
	items.push_back(StringUtil::Format("%s=%g", MPF_COST_CARRY, carry));
	return StringUtil::Join(items, " ");
}

MPFKernelCost MPFCostOptions::ParseKernelCost(const string &text) {
	const auto name = StringUtil::Lower(text);
	if (name == "v40") {
		return MPFKernelCost::V40;
	}
	if (name == "dense") {
		return MPFKernelCost::DENSE;
	}
	if (name == "sparse") {
		return MPFKernelCost::SPARSE;
	}
	if (name == "min") {
		return MPFKernelCost::MIN;
	}
	throw InvalidInputException("mpf_kernel_cost must be 'v40', 'dense', 'sparse' or 'min' (got '%s')", text);
}

const char *MPFCostOptions::KernelCostName(MPFKernelCost kernel_cost) {
	switch (kernel_cost) {
	case MPFKernelCost::DENSE:
		return "dense";
	case MPFKernelCost::SPARSE:
		return "sparse";
	case MPFKernelCost::MIN:
		return "min";
	default:
		return "v40";
	}
}

MPFKernel MPFCostOptions::ChooseKernel(const MPFKernelFeatures &features) const {
	switch (kernel_cost) {
	case MPFKernelCost::DENSE:
		return MPFKernel::DENSE;
	case MPFKernelCost::SPARSE:
		return MPFKernel::SPARSE;
	case MPFKernelCost::MIN:
		// A tie keeps the dense result, which the library has used for longest
		return weights.KernelCost(MPFKernel::SPARSE, features) < weights.KernelCost(MPFKernel::DENSE, features)
		           ? MPFKernel::SPARSE
				   : MPFKernel::DENSE;
	default:
		return MPFKernel::NONE;
	}
}

MPFCostOptions MPFCostOptions::Get(ClientContext &context) {
	MPFCostOptions options;
	Value value;
	if (context.TryGetCurrentSetting("mpf_cost", value) && !value.IsNull()) {
		const auto mode = StringUtil::Lower(value.ToString());
		options.mode = mode == "choose"   ? MPFCostMode::CHOOSE
		               : mode == "report" ? MPFCostMode::REPORT
		                                  : MPFCostMode::OFF;
	}
	if (context.TryGetCurrentSetting("mpf_top_k", value) && !value.IsNull()) {
		options.top_k = idx_t(MaxValue<int64_t>(value.GetValue<int64_t>(), 0));
	}
	if (context.TryGetCurrentSetting("mpf_cost_ratio", value) && !value.IsNull()) {
		options.ratio = MaxValue<double>(value.GetValue<double>(), 0);
	}
	if (context.TryGetCurrentSetting("mpf_cost_weights", value) && !value.IsNull()) {
		options.weights = MPFCostWeights::Parse(value.ToString());
	}
	if (context.TryGetCurrentSetting("mpf_kernel_cost", value) && !value.IsNull()) {
		options.kernel_cost = ParseKernelCost(value.ToString());
	}
	return options;
}

} // namespace duckdb
