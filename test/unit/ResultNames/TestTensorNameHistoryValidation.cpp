/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

#include "src/Dialect/ONNX/TensorName.hpp"

#include "mlir/AsmParser/AsmParser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace onnx_mlir;

int main() {
  using Validity = TensorNameHistoryValidity;
  MLIRContext context;
  auto endpoint = RankedTensorType::get({3, 2}, Float32Type::get(&context));
  auto dynamicEndpoint = RankedTensorType::get(
      {3, ShapedType::kDynamic}, Float32Type::get(&context));
  struct TestCase {
    const char *entry;
    Validity expected;
  };
  const TestCase cases[] = {
      {R"("x")", Validity::Valid},
      {R"("")", Validity::Unchecked},
      {R"([])", Validity::Invalid},
      {R"([42])", Validity::Invalid},
      {R"(["x", "Reshape"])", Validity::Invalid},
      {R"(["x", ["Reshape", [6]]])", Validity::Invalid},
      {R"(["x", ["Reshape", ["six"], [3, 2]]])", Validity::Invalid},
      {R"(["x", ["Reshape", [0, 6], [3, 2]]])", Validity::Invalid},
      {R"(["x", ["Reshape", [6], [3, 2]]])", Validity::Valid},
      {R"(["x", ["Reshape", [7], [3, 2]]])", Validity::Invalid},
      {R"(["x", ["Reshape", [6], [2, 3]]])", Validity::Invalid},
      {R"(["x", ["Reshape", [9223372036854775807, 3], [3, 2]]])",
          Validity::Unchecked},
      {R"(["x", ["Transpose", [2, 3], [1, 0], [3, 2]]])", Validity::Valid},
      {R"(["x", ["Transpose", [2, 3], [1, 1], [3, 2]]])", Validity::Invalid},
      {R"(["x", ["Transpose", [2, 3], [2, 0], [3, 2]]])", Validity::Invalid},
      {R"(["x", ["Transpose", [2, 3], [0, 1], [3, 2]]])", Validity::Invalid},
      {R"(["x", ["Reshape", [6], [2, 3]], ["Transpose", [2, 3], [1, 0], [3, 2]]])",
          Validity::Valid},
      {R"(["x", ["Reshape", [6], [6]], ["Transpose", [2, 3], [1, 0], [3, 2]]])",
          Validity::Invalid},
      {R"(["x", ["MultiUseConflict"]])", Validity::Unchecked},
      {R"(["x", ["FutureTransform"], ["Reshape", [7], [3, 2]]])",
          Validity::Invalid},
  };
  for (const TestCase &test : cases) {
    auto entry = parseAttribute(test.entry, &context);
    if (!entry || validateTensorNameHistory(entry, endpoint) != test.expected) {
      llvm::errs() << "Unexpected validation result for " << test.entry << '\n';
      return 1;
    }
  }

  auto reshape = parseAttribute(R"(["x", ["Reshape", [6], [3, 2]]])", &context);
  if (validateTensorNameHistory(reshape, dynamicEndpoint) !=
          Validity::Unchecked ||
      validateTensorNameHistory({}, endpoint) != Validity::Unchecked)
    return 1;
  auto dynamicContradiction = RankedTensorType::get(
      {2, ShapedType::kDynamic}, Float32Type::get(&context));
  if (validateTensorNameHistory(reshape, dynamicContradiction) !=
          Validity::Invalid ||
      validateTensorNameHistory(reshape, {}) != Validity::Unchecked)
    return 1;
  auto emptyTensor = RankedTensorType::get({0, 6}, Float32Type::get(&context));
  auto emptyReshape =
      parseAttribute(R"(["x", ["Reshape", [0], [0, 6]]])", &context);
  if (validateTensorNameHistory(emptyReshape, emptyTensor) != Validity::Valid)
    return 1;
  return 0;
}
