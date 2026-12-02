// Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights reserved.

#pragma once

#include "src/Dialect/ONNX/TensorName.hpp"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <utility>

namespace onnx_mlir {

/// Merge result identities across CSE without changing its live hash keys.
/// CSE may replace or erase operations but must not create them. Apply the
/// accumulated ResultNames after its operation tables have been cleared.
class DeferredResultTensorNames {
  struct Names {
    llvm::SmallDenseSet<mlir::ArrayAttr, 4> records;
    bool unknown = false;

    Names() = default;
    explicit Names(mlir::Attribute attr) {
      auto entry = TensorNameEntry::parseForInspection(attr);
      auto alternatives = entry.getAlternatives();
      records.insert(alternatives.begin(), alternatives.end());
      unknown = entry.hasUnknown() ||
                entry.getState() == TensorNameEntry::State::Invalid ||
                entry.getState() == TensorNameEntry::State::NoOverride;
      // Missing and legacy empty result records may acquire a valid alias.
      if (entry.isLegacyEmptyResult() && records.empty())
        unknown = false;
    }

    // Merge the aliases and report whether the inputs differed.
    bool merge(const Names &other) {
      const auto size = records.size();
      const bool different =
          unknown != other.unknown || size != other.records.size();
      records.insert(other.records.begin(), other.records.end());
      unknown |= other.unknown;
      // Insertion detects differences between sets of the same size.
      return different || records.size() != size;
    }

    TensorNameEntry asEntry(mlir::MLIRContext *context) const {
      if (records.empty())
        return TensorNameEntry::parse(
            unknown ? TensorNameEntry::explicitUnknown().toAttr(context)
                    : mlir::Attribute{});
      mlir::SmallVector<mlir::Attribute> entries;
      if (unknown)
        entries.push_back(mlir::ArrayAttr::get(
            context, {mlir::StringAttr::get(context, "")}));
      llvm::append_range(entries, records);
      // The entry decoder sorts full records and removes exact duplicates.
      return TensorNameEntry::parse(mlir::ArrayAttr::get(context, entries));
    }
  };

  struct ResultEntry {
    Names names;
    mlir::Attribute original;
    bool changed = false;
  };

  llvm::DenseMap<mlir::Value, ResultEntry> results;
  mlir::MLIRContext *context;

  void mergeResults(mlir::Operation *source, mlir::Operation *target) {
    for (auto [oldValue, newValue] :
        llvm::zip_equal(source->getResults(), target->getResults())) {
      auto oldResult = results.find(oldValue);
      auto newResult = results.find(newValue);
      assert(oldResult != results.end() && newResult != results.end() &&
             "CSE may only replace pre-existing operations in this scope");
      const auto &incoming = oldResult->second;
      auto &survivor = newResult->second;
      const bool different = survivor.names.merge(incoming.names);
      survivor.changed |= incoming.changed || different;
    }
  }

public:
  using ReadResultName = llvm::function_ref<mlir::Attribute(mlir::Value)>;

  /// Snapshot every result while the pre-CSE operations are still live.
  DeferredResultTensorNames(mlir::Operation *scope, ReadResultName readResult)
      : context(scope->getContext()) {
    scope->walk([&](mlir::Operation *op) {
      for (mlir::Value value : op->getResults()) {
        mlir::Attribute original = readResult(value);
        results.try_emplace(value, ResultEntry{Names(original), original});
      }
    });
  }

  /// Record a whole-operation replacement with structurally equivalent bodies.
  /// Corresponding nested results also retain their identities before erasure.
  void notifyReplacement(mlir::Operation *oldOp, mlir::Operation *replacement) {
    if (oldOp == replacement)
      return;
    mlir::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> worklist{
        {oldOp, replacement}};
    while (!worklist.empty()) {
      auto [source, target] = worklist.pop_back_val();
      assert(source->getName() == target->getName() &&
             source->getNumOperands() == target->getNumOperands() &&
             source->getResultTypes() == target->getResultTypes() &&
             source->getNumRegions() == target->getNumRegions() &&
             "expected a complete structurally equivalent CSE replacement");
      mergeResults(source, target);
      for (auto [oldRegion, newRegion] :
          llvm::zip_equal(source->getRegions(), target->getRegions()))
        for (auto [oldBlock, newBlock] : llvm::zip_equal(oldRegion, newRegion))
          for (auto [oldChild, newChild] : llvm::zip_equal(oldBlock, newBlock))
            worklist.emplace_back(&oldChild, &newChild);
    }
  }

  void notifyErased(mlir::Operation *op) {
    op->walk([&](mlir::Operation *erased) {
      for (mlir::Value value : erased->getResults())
        results.erase(value);
    });
  }

  /// Publish the surviving result rows after CSE has discarded its hash keys.
  void apply(mlir::Operation *scope) {
    scope->walk([&](mlir::Operation *op) {
      bool changed = false;
      mlir::SmallVector<mlir::Attribute> row;
      for (mlir::Value value : op->getResults()) {
        auto found = results.find(value);
        assert(found != results.end() && "CSE does not create operations");
        const auto &entry = found->second;
        changed |= entry.changed;
        row.push_back(entry.changed && (!entry.names.records.empty() ||
                                           entry.names.unknown)
                          ? entry.names.asEntry(context).toAttrForResult(value)
                          : entry.original);
      }
      if (!changed)
        return;
      // Preserve untouched result slots and absent tails. Interior holes use
      // the existing legacy empty encoding so later indexes do not move.
      while (!row.empty() && !row.back())
        row.pop_back();
      for (auto &name : row)
        if (!name)
          name = mlir::StringAttr::get(context, "");
      op->setAttr("ResultNames", mlir::ArrayAttr::get(context, row));
    });
    results.clear();
  }
};

} // namespace onnx_mlir
