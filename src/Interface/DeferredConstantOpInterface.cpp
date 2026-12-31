// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

#include "src/Interface/DeferredConstantOpInterface.hpp"

#include "src/Interface/DeferredConstantOpInterface.cpp.inc"

namespace mlir {

bool isDeferredConstant(Value value) {
  auto result = dyn_cast<OpResult>(value);
  if (!result)
    return false;
  auto deferred = dyn_cast<DeferredConstantOpInterface>(result.getOwner());
  if (!deferred)
    return false;
  if (auto semantics = deferred.hasDeferredConstantSemantics())
    return *semantics;
  return deferred.isDeferredConstantResult(result.getResultNumber());
}

bool isDeferredConstantOp(Operation *op) {
  auto deferred = dyn_cast_if_present<DeferredConstantOpInterface>(op);
  if (!deferred || op->getNumResults() == 0)
    return false;
  if (auto semantics = deferred.hasDeferredConstantSemantics())
    return *semantics;
  for (unsigned index = 0, end = op->getNumResults(); index != end; ++index)
    if (!deferred.isDeferredConstantResult(index))
      return false;
  return true;
}

} // namespace mlir
