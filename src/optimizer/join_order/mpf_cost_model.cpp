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

MPFCostWeights::MPFCostWeights() : carry(MPF_COST_CARRY_DEFAULT) {
	for (idx_t i = 0; i < MPF_COST_FEATURES; i++) {
		weights[i] = MPF_COST_DEFAULTS[i].weight;
	}
}

const char *MPFCostWeights::FeatureName(idx_t feature) {
	return MPF_COST_DEFAULTS[feature].name;
}

double MPFCostWeights::Cost(const MPFCostFeatures &features) const {
	double cost = 0;
	for (idx_t i = 0; i < MPF_COST_FEATURES; i++) {
		cost += weights[i] * features[i];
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
		idx_t feature = 0;
		while (feature < MPF_COST_FEATURES && name != MPF_COST_DEFAULTS[feature].name) {
			feature++;
		}
		if (feature == MPF_COST_FEATURES) {
			vector<string> names;
			for (auto &weight : MPF_COST_DEFAULTS) {
				names.push_back(weight.name);
			}
			names.push_back(MPF_COST_CARRY);
			throw InvalidInputException("mpf_cost_weights: unknown name '%s' (known: %s)", name,
			                            StringUtil::Join(names, ", "));
		}
		result.weights[feature] = value;
	}
	return result;
}

string MPFCostWeights::ToString() const {
	vector<string> items;
	for (idx_t i = 0; i < MPF_COST_FEATURES; i++) {
		items.push_back(StringUtil::Format("%s=%g", FeatureName(i), weights[i]));
	}
	items.push_back(StringUtil::Format("%s=%g", MPF_COST_CARRY, carry));
	return StringUtil::Join(items, " ");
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
	return options;
}

} // namespace duckdb
