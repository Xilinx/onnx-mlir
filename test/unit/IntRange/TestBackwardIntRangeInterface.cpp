/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/BackwardIntRangeInterface.hpp"
#include "src/Dialect/ONNX/IntRangeHelpers.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Interface/InferBackwardIntRangeInterface.hpp"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

using namespace mlir;
using namespace onnx_mlir;

namespace {

using intrange_detail::intersectIntRanges;
using Range = ConstantIntRanges;
using Ranges = ArrayRef<BackwardIntRange>;

const BackwardIntRange unknown;
const BackwardIntRange emptyRange = BackwardIntRange::empty();

Range sInterval(int64_t lo, int64_t hi, unsigned width = 64) {
  return Range::fromSigned(APInt(width, lo, true), APInt(width, hi, true));
}

Range uInterval(uint64_t lo, uint64_t hi, unsigned width = 64) {
  return Range::fromUnsigned(APInt(width, lo, false), APInt(width, hi, false));
}

// The outer optional indicates whether the callback ran for the operand.
using OperandUpdate = std::optional<std::optional<Range>>;

class Test {
public:
  MLIRContext context;
  OpBuilder builder;
  OwningOpRef<ModuleOp> module;
  bool good = true;

  explicit Test(
      void (*registerModels)(
          DialectRegistry &) = registerONNXAllIntRangeInterfaceExternalModels)
      : builder(&context) {
    DialectRegistry registry;
    registry.insert<ONNXDialect>();
    if (registerModels)
      registerModels(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
    module = ModuleOp::create(builder.getUnknownLoc());
    builder.setInsertionPointToEnd(module->getBody());
  }

  RankedTensorType tensor(unsigned width = 64, ArrayRef<int64_t> shape = {4},
      bool unsignedType = false) {
    return RankedTensorType::get(shape,
        IntegerType::get(&context, width,
            unsignedType ? IntegerType::Unsigned : IntegerType::Signless));
  }

  Operation *make(StringRef name, ValueRange operands, TypeRange results,
      ArrayRef<NamedAttribute> attrs = {}) {
    OperationState state(builder.getUnknownLoc(), name);
    state.addOperands(operands);
    state.addTypes(results);
    state.addAttributes(attrs);
    return builder.create(state);
  }

  Value input(Type type) {
    return make("builtin.unrealized_conversion_cast", {}, {type})->getResult(0);
  }

  Value none() { return input(builder.getNoneType()); }

  NamedAttribute integer(StringRef name, int64_t value) {
    return builder.getNamedAttr(
        name, builder.getIntegerAttr(
                  builder.getIntegerType(64, /*isSigned=*/true), value));
  }

  NamedAttribute string(StringRef name, StringRef value) {
    return builder.getNamedAttr(name, builder.getStringAttr(value));
  }

  NamedAttribute typeAttr(StringRef name, Type value) {
    return builder.getNamedAttr(name, TypeAttr::get(value));
  }

  Value constant(RankedTensorType type, ArrayRef<int64_t> values) {
    SmallVector<APInt> integers;
    unsigned width = cast<IntegerType>(type.getElementType()).getWidth();
    bool unsignedType =
        cast<IntegerType>(type.getElementType()).isUnsigned() || width == 1;
    for (int64_t value : values)
      integers.emplace_back(width, static_cast<uint64_t>(value), !unsignedType);
    auto elements = DenseElementsAttr::get(type, integers);
    return make(
        "onnx.Constant", {}, {type}, {builder.getNamedAttr("value", elements)})
        ->getResult(0);
  }

  void expectSigned(Operation *op, Ranges results, int64_t lo, int64_t hi,
      unsigned operand = 0, Ranges operands = {}) {
    expectBounds(op, results, lo, hi, /*isSigned=*/true, operand, operands);
  }

  void expectUnsigned(Operation *op, Ranges results, uint64_t lo, uint64_t hi,
      unsigned operand = 0, Ranges operands = {}) {
    expectBounds(op, results, lo, hi, /*isSigned=*/false, operand, operands);
  }

  void expectNoUpdate(Operation *op, Ranges results, unsigned operand = 0,
      Ranges operands = {}) {
    if (infer(op, results, operand, operands))
      failure(op, operand) << "expected no update\n";
  }

  void expectEmpty(Operation *op, Ranges results, unsigned operand = 0,
      Ranges operands = {}) {
    auto update = infer(op, results, operand, operands);
    if (!update || *update)
      failure(op, operand) << "expected empty element-set update\n";
  }

  void check(bool cond, StringRef msg) {
    if (!cond) {
      llvm::errs() << "FAILED: " << msg << "\n";
      good = false;
    }
  }

private:
  llvm::raw_ostream &failure(Operation *op, unsigned operand) {
    good = false;
    return llvm::errs() << op->getName() << " operand " << operand << ": ";
  }

  OperandUpdate infer(
      Operation *op, Ranges results, unsigned operand, Ranges operands) {
    auto iface = dyn_cast<InferBackwardIntRangeInterface>(op);
    if (!iface) {
      failure(op, operand) << "missing backward interface\n";
      return std::nullopt;
    }
    SmallVector<BackwardIntRange> defaultOperands;
    if (operands.empty()) {
      defaultOperands.resize(op->getNumOperands());
      operands = defaultOperands;
    }
    OperandUpdate update;
    iface.inferOperandRanges(
        results, operands, [&](unsigned index, std::optional<Range> candidate) {
          if (index == operand)
            update.emplace(candidate);
        });
    return update;
  }

  void expectBounds(Operation *op, Ranges results, uint64_t lo, uint64_t hi,
      bool isSigned, unsigned operand, Ranges operands) {
    auto update = infer(op, results, operand, operands);
    unsigned width =
        Range::getStorageBitwidth(op->getOperand(operand).getType());
    APInt expectedLo(width, lo, isSigned), expectedHi(width, hi, isSigned);
    if (update && *update) {
      const Range &actual = **update;
      if ((isSigned ? actual.smin() : actual.umin()) == expectedLo &&
          (isSigned ? actual.smax() : actual.umax()) == expectedHi)
        return;
    }
    auto &os = failure(op, operand);
    os << "expected " << (isSigned ? "signed" : "unsigned") << " [";
    expectedLo.print(os, isSigned);
    os << ", ";
    expectedHi.print(os, isSigned);
    os << "], got ";
    if (!update)
      os << "<no update>\n";
    else if (!*update)
      os << "<empty>\n";
    else
      os << **update << "\n";
  }
};

void registration(Test &t) {
  auto identity = [](Test &fixture) {
    auto type = fixture.tensor();
    return fixture.make("onnx.Identity", {fixture.input(type)}, {type});
  };
  Test plain(nullptr);
  t.check(!isa<InferBackwardIntRangeInterface>(identity(plain)),
      "unregistered context must not attach backward interface");
  Test backwardOnly(registerONNXBackwardIntRangeInterfaceExternalModels);
  Operation *idOp = identity(backwardOnly);
  t.check(isa<InferBackwardIntRangeInterface>(idOp),
      "backward registration attaches backward interface");
  t.check(!isa<InferIntRangeInterface>(idOp),
      "backward-only registration does not attach forward interface");

  // Selection ops have no backward model.
  auto i64Type = t.tensor(64, {4});
  Value data = t.input(i64Type);
  t.check(!isa<InferBackwardIntRangeInterface>(
              t.make("onnx.Slice", {data, data, data, data, data}, {i64Type})),
      "Slice must not attach backward interface");
  t.check(!isa<InferBackwardIntRangeInterface>(
              t.make("onnx.Gather", {data, data}, {i64Type})),
      "Gather must not attach backward interface");
}

void rangeIntersection(Test &t) {
  auto expect = [&](Range lhs, Range rhs, std::optional<Range> expected,
                    StringRef message) {
    t.check(intersectIntRanges(lhs, rhs) == expected, message);
  };
  expect(sInterval(0, 5, 8), sInterval(10, 20, 8), std::nullopt,
      "disjoint signed ranges must be empty");
  expect(sInterval(-5, 5, 8), sInterval(2, 10, 8), sInterval(2, 5, 8),
      "signed intersection must cross-tighten unsigned view");
  expect(uInterval(125, 130, 8), sInterval(-128, -126, 8),
      sInterval(-128, -126, 8), "unsigned/signed cross-boundary intersection");
  expect(sInterval(-5, 5, 8), uInterval(10, 240, 8), std::nullopt,
      "disjoint cyclic arcs across signed/unsigned views must be empty");
  // The intersection keeps unsigned values 5..10 and 246..250.
  expect(sInterval(-10, 10, 8), uInterval(5, 250, 8),
      Range{APInt(8, 5), APInt(8, 250), APInt(8, -10, true), APInt(8, 10)},
      "two surviving arcs maintain exact signed and unsigned hulls");
  expect(uInterval(0, 1, 1), uInterval(0, 0, 1), uInterval(0, 0, 1),
      "i1 intersection with 0");
  expect(uInterval(0, 0, 1), uInterval(1, 1, 1), std::nullopt,
      "i1 disjoint 0 and 1 must be empty");
}

void structuralOps(Test &t) {
  auto type = t.tensor();
  auto reshaped = t.tensor(64, {2, 2});
  auto unsqueezed = t.tensor(64, {1, 4});
  auto flattened = t.tensor(64, {4, 1});
  Value data = t.input(type);
  Value data2D = t.input(unsqueezed);
  Value shape = t.constant(t.tensor(64, {2}), {2, 2});
  Value axis0 = t.constant(t.tensor(64, {1}), {0});
  Range r = sInterval(10, 20);

  for (Operation *op : {t.make("onnx.Identity", {data}, {type}),
           t.make("onnx.Reshape", {data, shape}, {reshaped}),
           t.make("onnx.Transpose", {data}, {type}),
           t.make("onnx.Squeeze", {data2D, axis0}, {type}),
           t.make("onnx.Unsqueeze", {data, axis0}, {unsqueezed}),
           t.make("onnx.Flatten", {data}, {flattened})})
    t.expectSigned(op, {r}, 10, 20);

  // Expand: non-zero broadcast refines; zero-dim or dynamic broadcast skips.
  auto expanded = t.tensor(64, {2, 4});
  auto emptyExpanded = t.tensor(64, {0, 4});
  auto dynExpanded = t.tensor(64, {ShapedType::kDynamic, 4});
  Value expandShape = t.constant(t.tensor(64, {2}), {2, 4});
  Value emptyExpandShape = t.constant(t.tensor(64, {2}), {0, 4});
  Value dynExpandShape = t.input(t.tensor(64, {2}));
  t.expectSigned(
      t.make("onnx.Expand", {data, expandShape}, {expanded}), {r}, 10, 20);
  t.expectNoUpdate(
      t.make("onnx.Expand", {data, emptyExpandShape}, {emptyExpanded}), {r});
  t.expectNoUpdate(
      t.make("onnx.Expand", {data, dynExpandShape}, {dynExpanded}), {r});
  auto dyn1D = t.tensor(64, {ShapedType::kDynamic});
  Value dynData = t.input(dyn1D);
  Value dynShape = t.input(t.tensor(64, {1}));
  t.expectNoUpdate(t.make("onnx.Expand", {dynData, dynShape}, {dyn1D}), {r});

  // Tile: positive constant repeats or statically positive output refines;
  // zero repeat or dynamic output with non-constant repeats skips.
  Value posRepeats = t.constant(t.tensor(64, {1}), {2});
  Value zeroRepeats = t.constant(t.tensor(64, {1}), {0});
  Value dynRepeats = t.input(t.tensor(64, {1}));
  t.expectSigned(t.make("onnx.Tile", {data, posRepeats}, {t.tensor(64, {8})}),
      {r}, 10, 20);
  t.expectNoUpdate(
      t.make("onnx.Tile", {data, zeroRepeats}, {t.tensor(64, {0})}), {r});
  t.expectSigned(t.make("onnx.Tile", {data, dynRepeats}, {t.tensor(64, {8})}),
      {r}, 10, 20);
  t.expectNoUpdate(t.make("onnx.Tile", {data, dynRepeats}, {dyn1D}), {r});

  // Concat: broadcasts result bound to every input.
  Value other = t.input(type);
  Operation *concat = t.make("onnx.Concat", {data, other}, {t.tensor(64, {8})},
      {t.integer("axis", 0)});
  for (unsigned operand : {0u, 1u})
    t.expectSigned(concat, {r}, 10, 20, operand);

  // Pad: non-negative pads refines; negative pad skips.
  Value nonNegPads = t.constant(t.tensor(64, {2}), {1, 2});
  Value negPads = t.constant(t.tensor(64, {2}), {-1, 2});
  t.expectSigned(t.make("onnx.Pad", {data, nonNegPads, t.none(), t.none()},
                     {t.tensor(64, {7})}, {t.string("mode", "constant")}),
      {r}, 10, 20);
  t.expectNoUpdate(t.make("onnx.Pad", {data, negPads, t.none(), t.none()},
                       {t.tensor(64, {5})}, {t.string("mode", "constant")}),
      {r});

  // Split: all results known -> union; missing one result -> no update.
  Operation *split = t.make("onnx.Split", {data, t.none()},
      {t.tensor(64, {2}), t.tensor(64, {2})}, {t.integer("axis", 0)});
  t.expectSigned(split, {sInterval(1, 5), sInterval(10, 12)}, 1, 12);
  t.expectNoUpdate(split, {sInterval(1, 5), unknown});
  t.expectSigned(split, {sInterval(1, 5), emptyRange}, 1, 5);
  t.expectEmpty(split, {emptyRange, emptyRange});
  t.expectNoUpdate(split, {emptyRange, unknown});

  // Empty result propagates backward only when the output covers the operand.
  t.expectEmpty(t.make("onnx.Identity", {data}, {type}), {emptyRange});
  t.expectEmpty(
      t.make("onnx.Expand", {data, expandShape}, {expanded}), {emptyRange});
  t.expectNoUpdate(
      t.make("onnx.Expand", {data, emptyExpandShape}, {emptyExpanded}),
      {emptyRange});
  t.expectEmpty(t.make("onnx.Tile", {data, posRepeats}, {t.tensor(64, {8})}),
      {emptyRange});
  t.expectNoUpdate(
      t.make("onnx.Tile", {data, zeroRepeats}, {t.tensor(64, {0})}),
      {emptyRange});
  for (unsigned operand : {0u, 1u})
    t.expectEmpty(concat, {emptyRange}, operand);
  t.expectEmpty(t.make("onnx.Pad", {data, nonNegPads, t.none(), t.none()},
                    {t.tensor(64, {7})}, {t.string("mode", "constant")}),
      {emptyRange});
  t.expectNoUpdate(t.make("onnx.Pad", {data, negPads, t.none(), t.none()},
                       {t.tensor(64, {5})}, {t.string("mode", "constant")}),
      {emptyRange});
}

void arithmeticAndUnary(Test &t) {
  auto type = t.tensor();
  Value a = t.input(type);
  Value b = t.input(type);
  Value five = t.constant(t.tensor(64, {}), {5});
  Range result = sInterval(10, 20);

  // Add with constant scalar rhs (resolved directly even with uninitialized
  // operandRanges).
  Operation *addCst = t.make("onnx.Add", {a, five}, {type});
  t.expectSigned(addCst, {result}, 5, 15);

  // Add with two variable operands: result + one operand -> other operand.
  Operation *addVar = t.make("onnx.Add", {a, b}, {type});
  t.expectSigned(addVar, {result}, 6, 18, 0, {unknown, sInterval(2, 4)});
  t.expectNoUpdate(addVar, {result}, 1, {unknown, sInterval(2, 4)});
  t.expectSigned(addVar, {result}, 7, 19, 1, {sInterval(1, 3), unknown});
  t.expectNoUpdate(addVar, {result});

  // Sub with two variable operands: both directions.
  Operation *subVar = t.make("onnx.Sub", {a, b}, {type});
  t.expectSigned(subVar, {result}, 12, 24, 0, {unknown, sInterval(2, 4)});
  t.expectSigned(subVar, {result}, 5, 20, 1, {sInterval(25, 30), unknown});

  // Fixed-width wraparound soundness in i8:
  // (a + 10) mod 256 in [-125, -120] => a in [121, 126].
  auto i8Type = t.tensor(8);
  Value a8 = t.input(i8Type);
  Value ten8 = t.constant(t.tensor(8, {}), {10});
  Operation *add8 = t.make("onnx.Add", {a8, ten8}, {i8Type});
  t.expectSigned(add8, {sInterval(-125, -120, 8)}, 121, 126);
  // Crossing signed wrap boundary widens signed range soundly to [-128, 127].
  t.expectSigned(add8, {sInterval(-125, 125, 8)}, -128, 127);

  // Zero-dim broadcast on Add must not refine non-empty operand.
  Value emptyB = t.input(t.tensor(64, {0, 4}));
  Operation *addEmpty = t.make("onnx.Add", {a, emptyB}, {t.tensor(64, {0, 4})});
  t.expectNoUpdate(addEmpty, {result}, 0, {unknown, sInterval(2, 4)});

  // Equal dynamic shapes can broadcast 1 with 0 to an empty result; skip.
  auto dyn1D = t.tensor(64, {ShapedType::kDynamic});
  Value dynA = t.input(dyn1D), dynB = t.input(dyn1D);
  Operation *addDyn = t.make("onnx.Add", {dynA, dynB}, {dyn1D});
  t.expectNoUpdate(addDyn, {result}, 0, {unknown, sInterval(2, 4)});

  // Neg & Abs.
  t.expectSigned(t.make("onnx.Neg", {a}, {type}), {sInterval(3, 9)}, -9, -3);
  t.expectSigned(t.make("onnx.Neg", {a8}, {i8Type}), {sInterval(-128, -128, 8)},
      -128, -128);
  Operation *abs = t.make("onnx.Abs", {a8}, {i8Type});
  t.expectSigned(abs, {sInterval(0, 10, 8)}, -10, 10);
  t.expectSigned(abs, {sInterval(-128, -1, 8)}, -128, -128);
  t.expectEmpty(abs, {sInterval(-5, -1, 8)});
  t.expectNoUpdate(abs, {sInterval(-128, 10, 8)});
  auto u8Type = t.tensor(8, {4}, /*unsignedType=*/true);
  Value u8a = t.input(u8Type);
  t.expectUnsigned(
      t.make("onnx.Abs", {u8a}, {u8Type}), {uInterval(3, 9, 8)}, 3, 9);

  // Min / Max one-sided bounds.
  Range minMaxResult = sInterval(-10, 20, 8);
  Operation *maxOp = t.make("onnx.Max", {a8, a8}, {i8Type});
  t.expectSigned(maxOp, {minMaxResult}, -128, 20);
  Operation *minOp = t.make("onnx.Min", {a8, a8}, {i8Type});
  t.expectSigned(minOp, {minMaxResult}, -10, 127);
  // Equal dynamic shapes on Max must not assume coverage; static positive
  // output still proves coverage for a dynamic operand.
  Operation *maxDyn = t.make("onnx.Max", {dynA, dynB}, {dyn1D});
  for (unsigned operand : {0u, 1u})
    t.expectNoUpdate(maxDyn, {sInterval(-10, 20)}, operand);
  Value dynA8 = t.input(t.tensor(8, {ShapedType::kDynamic}));
  Operation *maxDynToStatic = t.make("onnx.Max", {dynA8, a8}, {i8Type});
  t.expectSigned(maxDynToStatic, {minMaxResult}, -128, 20);
  // Unsigned variadic Min / Max and zero-dim broadcast bail-out.
  Value u8b = t.input(u8Type), u8c = t.input(u8Type);
  Operation *maxU8 = t.make("onnx.Max", {u8a, u8b, u8c}, {u8Type});
  t.expectUnsigned(maxU8, {uInterval(10, 200, 8)}, 0, 200, 2);
  Operation *minU8 = t.make("onnx.Min", {u8a, u8b, u8c}, {u8Type});
  t.expectUnsigned(minU8, {uInterval(10, 200, 8)}, 10, 255, 1);
  Value u8Empty = t.input(t.tensor(8, {0, 4}, /*unsignedType=*/true));
  Operation *maxU8Empty = t.make(
      "onnx.Max", {u8a, u8Empty}, {t.tensor(8, {0, 4}, /*unsignedType=*/true)});
  t.expectNoUpdate(maxU8Empty, {uInterval(10, 200, 8)});
}

void multiplicativeArithmetic(Test &t) {
  auto i8Type = t.tensor(8);
  Value lhs = t.input(i8Type);
  Value rhs = t.input(i8Type);

  Operation *mul = t.make("onnx.Mul", {lhs, rhs}, {i8Type});
  t.expectSigned(mul, {sInterval(20, 24, 8)}, 7, 12, 0,
      {sInterval(0, 15, 8), sInterval(2, 3, 8)});
  t.expectSigned(mul, {sInterval(-24, -20, 8)}, 3, 6, 1,
      {sInterval(-8, -4, 8), sInterval(1, 8, 8)});

  // The product 8 has two inverse images under multiplication by 2 in i8.
  Value two = t.constant(t.tensor(8, {}), {2});
  Operation *mulByTwo = t.make("onnx.Mul", {lhs, two}, {i8Type});
  t.expectSigned(mulByTwo, {sInterval(8, 8, 8)}, -124, 4);
  t.expectUnsigned(mulByTwo, {sInterval(8, 8, 8)}, 4, 132);
  Value three = t.constant(t.tensor(8, {}), {3});
  Operation *mulByThree = t.make("onnx.Mul", {lhs, three}, {i8Type});
  t.expectSigned(mulByThree, {sInterval(4, 4, 8)}, -84, -84);
  Value four = t.constant(t.tensor(8, {}), {4});
  Operation *mulByFour = t.make("onnx.Mul", {lhs, four}, {i8Type});
  t.expectEmpty(mulByFour, {sInterval(3, 3, 8)});

  Operation *div = t.make("onnx.Div", {lhs, rhs}, {i8Type});
  t.expectNoUpdate(div, {unknown}, 0, {unknown, sInterval(2, 4, 8)});
  t.expectSigned(
      div, {sInterval(2, 3, 8)}, -15, -4, 0, {unknown, sInterval(-4, -2, 8)});
  t.expectSigned(
      div, {sInterval(2, 3, 8)}, 5, 10, 1, {sInterval(19, 20, 8), unknown});
  t.expectSigned(div, {sInterval(-128, -128, 8)}, -128, -128, 0,
      {unknown, sInterval(-1, -1, 8)});
  t.expectEmpty(div, {sInterval(1, 1, 8)}, 0, {unknown, sInterval(0, 0, 8)});
  Operation *divByFour = t.make("onnx.Div", {lhs, four}, {i8Type});
  t.expectSigned(divByFour, {sInterval(-2, -1, 8)}, -11, -4);
  t.expectSigned(divByFour, {sInterval(0, 0, 8)}, -3, 3);

  auto u64Type = t.tensor(64, {4}, /*unsignedType=*/true);
  Value u64 = t.input(u64Type);
  Value maxU64 = t.constant(t.tensor(64, {}, /*unsignedType=*/true), {-1});
  uint64_t max = ~uint64_t{0};
  t.expectUnsigned(t.make("onnx.Div", {u64, maxU64}, {u64Type}),
      {uInterval(1, 1)}, max, max);

  Operation *mod = t.make("onnx.Mod", {lhs, rhs}, {i8Type});
  t.expectSigned(
      mod, {sInterval(5, 7, 8)}, 6, 11, 1, {sInterval(-4, -1, 8), unknown});
  Operation *floorMod = t.make("onnx.Mod", {lhs, four}, {i8Type});
  t.expectSigned(floorMod, {sInterval(3, 3, 8)}, -5, -1, 0,
      {sInterval(-8, -1, 8), unknown});
  t.expectEmpty(floorMod, {sInterval(4, 4, 8)});
  Operation *truncMod =
      t.make("onnx.Mod", {lhs, four}, {i8Type}, {t.integer("fmod", 1)});
  t.expectEmpty(
      truncMod, {sInterval(3, 3, 8)}, 0, {sInterval(-8, -1, 8), unknown});
  t.expectSigned(truncMod, {sInterval(-3, -3, 8)}, -7, -3, 0,
      {sInterval(-8, -1, 8), unknown});

  auto u8Type = t.tensor(8, {4}, /*unsignedType=*/true);
  Value u8 = t.input(u8Type);
  Value twoHundred = t.constant(t.tensor(8, {}, /*unsignedType=*/true), {200});
  t.expectUnsigned(t.make("onnx.Mod", {u8, twoHundred}, {u8Type}),
      {uInterval(130, 132, 8)}, 130, 132);

  auto emptyType = t.tensor(8, {0, 4});
  Value empty = t.input(emptyType);
  for (StringRef name : {"onnx.Mul", "onnx.Div", "onnx.Mod"})
    t.expectNoUpdate(
        t.make(name, {lhs, empty}, {emptyType}), {sInterval(1, 1, 8)});

  // Empty results propagate backward to covered operands across arithmetic ops.
  for (StringRef name : {"onnx.Add", "onnx.Sub", "onnx.Mul", "onnx.Div",
           "onnx.Mod", "onnx.Min", "onnx.Max"}) {
    Operation *covered = t.make(name, {lhs, rhs}, {i8Type});
    t.expectEmpty(covered, {emptyRange}, 0);
    t.expectEmpty(covered, {emptyRange}, 1);
    Operation *uncovered = t.make(name, {lhs, empty}, {emptyType});
    t.expectNoUpdate(uncovered, {emptyRange}, 0);
    t.expectEmpty(uncovered, {emptyRange}, 1);
  }
  t.expectEmpty(t.make("onnx.Neg", {lhs}, {i8Type}), {emptyRange});
  t.expectEmpty(t.make("onnx.Abs", {lhs}, {i8Type}), {emptyRange});
}

void castsAndClips(Test &t) {
  auto i8Type = t.tensor(8);
  auto u8Type = t.tensor(8, {4}, /*unsignedType=*/true);
  auto i16Type = t.tensor(16);
  auto i32Type = t.tensor(32);
  auto i64Type = t.tensor();
  auto boolType = t.tensor(1);
  auto makeCast = [&](RankedTensorType srcType, RankedTensorType dstType) {
    return t.make("onnx.Cast", {t.input(srcType)}, {dstType},
        {t.typeAttr("to", dstType.getElementType())});
  };

  // Same-width cast preserves bit patterns bijectively.
  t.expectSigned(makeCast(i8Type, u8Type), {uInterval(200, 250, 8)}, -56, -6);

  // Widening signed i8 -> i32.
  Operation *widenS = makeCast(i8Type, i32Type);
  t.expectSigned(widenS, {sInterval(10, 20, 32)}, 10, 20);
  t.expectSigned(widenS, {sInterval(100, 200, 32)}, 100, 127);
  t.expectEmpty(widenS, {sInterval(200, 300, 32)});

  // Widening unsigned ui8 -> i32.
  Operation *widenU = makeCast(u8Type, i32Type);
  t.expectUnsigned(widenU, {sInterval(0, 300, 32)}, 0, 255);
  t.expectEmpty(widenU, {sInterval(-5, -1, 32)});

  // Widening bool i1 -> i32.
  Operation *fromBool = makeCast(boolType, i32Type);
  t.expectUnsigned(fromBool, {sInterval(1, 5, 32)}, 1, 1);
  t.expectEmpty(fromBool, {sInterval(2, 5, 32)});

  // Narrowing to bool: false -> 0; true -> no refinement.
  Operation *toBool = makeCast(i32Type, boolType);
  t.expectSigned(toBool, {uInterval(0, 0, 1)}, 0, 0);
  t.expectNoUpdate(toBool, {uInterval(1, 1, 1)});

  // Narrowing i64 -> i32: only invertible when source fits without truncation.
  Operation *narrow = makeCast(i64Type, i32Type);
  Range narrowResult = sInterval(10, 20, 32);
  t.expectNoUpdate(narrow, {narrowResult});
  t.expectNoUpdate(narrow, {narrowResult}, 0, {sInterval(0, int64_t{1} << 40)});
  t.expectSigned(narrow, {narrowResult}, 10, 20, 0, {sInterval(0, 100)});
  // Both signed and unsigned fit, but result sign conflicts -> empty set.
  t.expectEmpty(narrow, {sInterval(-10, -5, 32)}, 0, {sInterval(0, 100)});
  // Signed-only fit (contains negative values).
  t.expectSigned(
      narrow, {sInterval(-10, 20, 32)}, -10, 20, 0, {sInterval(-100, 100)});
  // Unsigned-only fit (exceeds signed i8 max).
  t.expectUnsigned(makeCast(i16Type, i8Type), {uInterval(150, 180, 8)}, 150,
      180, 0, {uInterval(0, 200, 16)});

  // Clip: boundary-clamped vs strictly interior vs one-sided vs empty set.
  auto makeClip = [&](Value input, Value min, Value max) {
    return t.make("onnx.Clip", {input, min, max}, {input.getType()});
  };
  Value x = t.input(i8Type);
  Value lo = t.constant(t.tensor(8, {}), {0});
  Value hi = t.constant(t.tensor(8, {}), {10});
  Operation *clip = makeClip(x, lo, hi);
  Range interior = sInterval(2, 8, 8);
  t.expectNoUpdate(clip, {sInterval(0, 10, 8)});
  t.expectSigned(clip, {interior}, 2, 8);
  t.expectSigned(clip, {sInterval(2, 10, 8)}, 2, 127);
  t.expectEmpty(clip, {sInterval(15, 20, 8)});
  // Absent lower clamp passes lower bound through directly.
  t.expectSigned(makeClip(x, t.none(), hi), {sInterval(-20, 10, 8)}, -20, 127);
  // Dynamic-shaped Clip still refines (Clip is unary-shaped, not broadcast).
  auto dynI8 = t.tensor(8, {ShapedType::kDynamic});
  t.expectSigned(makeClip(t.input(dynI8), lo, hi), {interior}, 2, 8);
  // Inverted bounds (min > max): ONNX Clip outputs max; y == max is valid.
  Operation *clipInverted = makeClip(x, hi, lo);
  t.expectNoUpdate(clipInverted, {sInterval(0, 0, 8)});
  t.expectEmpty(clipInverted, {sInterval(1, 5, 8)});
  t.expectEmpty(clipInverted, {sInterval(-5, -1, 8)});
  // Unsigned Clip with non-constant limits supplied via operandRanges.
  Value u8x = t.input(u8Type);
  Value u8Lo = t.input(t.tensor(8, {}, /*unsignedType=*/true));
  Value u8Hi = t.input(t.tensor(8, {}, /*unsignedType=*/true));
  t.expectUnsigned(makeClip(u8x, u8Lo, u8Hi), {uInterval(20, 180, 8)}, 20, 180,
      0, {unknown, uInterval(10, 15, 8), uInterval(200, 250, 8)});
  // Mismatched limit element type must bail out without crashing.
  Value badHi = t.constant(t.tensor(64, {}), {10});
  Operation *clipBadLimit = makeClip(x, lo, badHi);
  t.expectNoUpdate(clipBadLimit, {interior});
  t.expectNoUpdate(clipBadLimit, {emptyRange});
  clipBadLimit->erase();

  // Empty results propagate backward through Cast and Clip.
  t.expectEmpty(widenS, {emptyRange});
  t.expectEmpty(narrow, {emptyRange});
  t.expectEmpty(clip, {emptyRange});
}

} // namespace

int main() {
  Test test;
  registration(test);
  rangeIntersection(test);
  structuralOps(test);
  arithmeticAndUnary(test);
  multiplicativeArithmetic(test);
  castsAndClips(test);
  test.check(succeeded(verify(test.module.get())),
      "all positive test fixtures must pass MLIR verification");
  if (!test.good)
    llvm::errs() << "ONNX backward integer range inference tests failed\n";
  return !test.good;
}
