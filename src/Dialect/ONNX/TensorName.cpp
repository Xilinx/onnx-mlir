// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include <algorithm>
#include <llvm/Support/raw_ostream.h>
#include <mlir/IR/AsmState.h>
#include <utility>

#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/TensorNameDetail.hpp"

using namespace mlir;

namespace onnx_mlir {

// == TensorName == //

TensorName::TensorName(std::string name) : name(std::move(name)) {}

namespace {

struct TensorNameAttribute {
  Attribute value;
  bool invalid = false;
};

TensorNameAttribute getTensorNameAttribute(Value value) {
  if (auto result = dyn_cast<OpResult>(value)) {
    Attribute attr = result.getOwner()->getAttr("ResultNames");
    if (!attr)
      return {};
    auto names = dyn_cast<ArrayAttr>(attr);
    if (!names)
      return {attr, true};
    if (result.getResultNumber() < names.size()) {
      Attribute entry = names[result.getResultNumber()];
      // Unit is not a result-name record.
      return {entry, isa<UnitAttr>(entry)};
    }
  } else if (auto argument = dyn_cast<BlockArgument>(value)) {
    auto function =
        dyn_cast_or_null<func::FuncOp>(argument.getOwner()->getParentOp());
    if (function && argument.getOwner() == &function.front()) {
      Attribute attr =
          function.getArgAttr(argument.getArgNumber(), "onnx.name");
      return {attr, attr && !isa<StringAttr>(attr)};
    }
  }
  return {};
}

} // namespace

TensorName::TensorName(Value value) {
  *this = getTensorNames(value).getUniqueName();
}

TensorName::TensorName(Attribute attr) {
  *this = TensorNameEntry::parse(attr).getUniqueName();
}

void tensor_name::canonicalizeAlternatives(
    SmallVectorImpl<ArrayAttr> &alternatives) {
  if (alternatives.size() < 2)
    return;
  AsmState printerState(alternatives.front().getContext());
  SmallVector<std::pair<std::string, ArrayAttr>> ordered;
  for (ArrayAttr record : alternatives) {
    std::string key;
    llvm::raw_string_ostream stream(key);
    record.print(stream, printerState);
    stream.flush();
    ordered.emplace_back(std::move(key), record);
  }
  llvm::sort(ordered, [](const auto &left, const auto &right) {
    return left.first < right.first;
  });
  alternatives.clear();
  for (const auto &[key, record] : ordered)
    if (alternatives.empty() || alternatives.back() != record)
      alternatives.push_back(record);
}

TensorNameEntry TensorNameEntry::invalid() {
  TensorNameEntry entry;
  entry.state = State::Invalid;
  return entry;
}

TensorNameEntry TensorNameEntry::explicitUnknown() {
  TensorNameEntry entry;
  entry.state = State::Unknown;
  entry.unknown = true;
  return entry;
}

TensorNameEntry TensorNameEntry::parse(Attribute attr) {
  return parseImpl(attr, /*canonicalize=*/true);
}

TensorNameEntry TensorNameEntry::parseForInspection(Attribute attr) {
  return parseImpl(attr, /*canonicalize=*/false);
}

TensorNameEntry TensorNameEntry::parseImpl(Attribute attr, bool canonicalize) {
  TensorNameEntry entry;
  if (!attr)
    return entry;
  if (isa<UnitAttr>(attr)) {
    entry.state = State::NoOverride;
    return entry;
  }
  if (auto name = dyn_cast<StringAttr>(attr)) {
    entry.unknown = name.getValue().empty();
    entry.legacyEmptyResult = entry.unknown;
    entry.state = entry.unknown ? State::Unknown : State::Known;
    if (!entry.unknown)
      entry.alternatives.push_back(ArrayAttr::get(attr.getContext(), {attr}));
    return entry;
  }
  SmallVector<Attribute> worklist{attr};
  while (!worklist.empty()) {
    auto record = dyn_cast<ArrayAttr>(worklist.pop_back_val());
    if (!record || record.empty()) {
      entry.state = State::Invalid;
      entry.alternatives.clear();
      return entry;
    }
    if (auto name = dyn_cast<StringAttr>(record[0])) {
      if ((name.getValue().empty() && record.size() != 1) ||
          !llvm::all_of(
              record.getValue().drop_front(), tensor_name::isTransformRecord)) {
        entry.state = State::Invalid;
        entry.alternatives.clear();
        return entry;
      }
      if (name.getValue().empty())
        entry.unknown = true;
      else
        entry.alternatives.push_back(record);
    } else {
      for (Attribute child : llvm::reverse(record))
        worklist.push_back(child);
    }
  }
  if (canonicalize)
    tensor_name::canonicalizeAlternatives(entry.alternatives);
  entry.state = entry.unknown ? State::Unknown : State::Known;
  return entry;
}

bool TensorNameEntry::blocksSingleNameFallback(
    bool /*allowEmptyResultName*/) const {
  return state == State::Invalid || alternatives.size() > 1;
}

TensorName TensorNameEntry::getUniqueName() const {
  if (state == State::Invalid || alternatives.size() != 1)
    return TensorName("");
  // Records were validated on entry. Construct the scalar projection without
  // decoding/normalizing the same entry again.
  auto record = alternatives.front();
  TensorName result("");
  result.name = cast<StringAttr>(record[0]).getValue().str();
  for (Attribute transform : record.getValue().drop_front())
    result.transforms.push_back(fromAttr(cast<ArrayAttr>(transform)));
  return result;
}

Attribute TensorNameEntry::toAttr(MLIRContext *context) const {
  if (state == State::Absent)
    return {};
  if (state == State::NoOverride)
    return UnitAttr::get(context);
  if (state == State::Invalid)
    return StringAttr::get(context, "");
  if (alternatives.empty()) {
    auto empty = StringAttr::get(context, "");
    return unknown && !legacyEmptyResult
               ? Attribute(ArrayAttr::get(context, {empty}))
               : Attribute(empty);
  }
  if (!unknown && alternatives.size() == 1) {
    auto record = alternatives.front();
    return record.size() == 1 ? record[0] : record;
  }
  SmallVector<Attribute> records;
  if (unknown)
    records.push_back(ArrayAttr::get(context, {StringAttr::get(context, "")}));
  llvm::append_range(records, alternatives);
  return ArrayAttr::get(context, records);
}

TensorNameEntry TensorNameEntry::withPlainNameSuffix(
    StringRef suffix, MLIRContext *context) const {
  TensorNameEntry result = *this;
  result.alternatives.clear();
  for (ArrayAttr record : alternatives) {
    SmallVector<Attribute> updated(record.getValue());
    if (record.size() == 1)
      updated[0] = StringAttr::get(
          context, cast<StringAttr>(record[0]).getValue().str() + suffix.str());
    result.alternatives.push_back(ArrayAttr::get(context, updated));
  }
  tensor_name::canonicalizeAlternatives(result.alternatives);
  return result;
}

TensorNameEntry getTensorNames(Value value) {
  auto attr = getTensorNameAttribute(value);
  return attr.invalid ? TensorNameEntry::invalid()
                      : TensorNameEntry::parse(attr.value);
}

TensorNameEntry getTensorNamesForInspection(Value value) {
  auto attr = getTensorNameAttribute(value);
  return attr.invalid ? TensorNameEntry::invalid()
                      : TensorNameEntry::parseForInspection(attr.value);
}

void TensorName::push_back(std::unique_ptr<Transform> transform) {
  if (auto *list = dyn_cast<ListTransform>(transform.get())) {
    for (auto &it : list->transforms) {
      push_back(std::move(it));
    }
    return;
  }
  transforms.push_back(std::move(transform));
}

Attribute TensorName::toAttr(MLIRContext *context) const {
  Attribute tnameAttr = StringAttr::get(context, llvm::Twine(name));
  if (!transforms.empty()) {
    SmallVector<Attribute> arrayAttr({tnameAttr});
    for (const auto &t : transforms)
      arrayAttr.push_back(t->toAttr(context));
    tnameAttr = ArrayAttr::get(context, arrayAttr);
  }
  return tnameAttr;
}

static LogicalResult setTensorNameAttribute(Value value, Attribute entry) {
  if (auto result = dyn_cast<OpResult>(value)) {
    MLIRContext *ctx = value.getContext();
    Operation *op = result.getOwner();
    unsigned idx = result.getResultNumber();

    SmallVector<Attribute> resultNames(
        op->getNumResults(), StringAttr::get(ctx));
    if (auto resultNamesAttr = op->getAttrOfType<ArrayAttr>("ResultNames")) {
      // The existing ResultNames array may have fewer entries than the op has
      // results (e.g. when a prior setTo only populated a subset, or the
      // attribute was carried from an op with a different result count).
      // Copy what we have and leave the rest as the default empty StringAttr.
      auto existing = resultNamesAttr.getValue();
      for (unsigned i = 0, e = std::min((unsigned)existing.size(),
                               (unsigned)resultNames.size());
          i < e; ++i)
        resultNames[i] = existing[i];
    }

    resultNames[idx] = entry;
    op->setAttr("ResultNames", ArrayAttr::get(ctx, resultNames));
    return success();
  }
  return failure();
}

LogicalResult setTensorNames(Value value, const TensorNameEntry &entry) {
  if (entry.getState() != TensorNameEntry::State::Known &&
      entry.getState() != TensorNameEntry::State::Unknown)
    return failure();
  return setTensorNameAttribute(value, entry.toAttrForResult(value));
}

LogicalResult TensorName::setTo(Value value) const {
  auto attr = toAttr(value.getContext());
  if (isa<ArrayAttr>(attr)) {
    auto entry = TensorNameEntry::parseForInspection(attr);
    if (entry.getState() == TensorNameEntry::State::Known)
      attr = entry.toAttrForResult(value);
  }
  return setTensorNameAttribute(value, attr);
}

} // namespace onnx_mlir
