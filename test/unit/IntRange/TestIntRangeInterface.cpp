/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/IntRangeInterface.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/OnnxElementsAttrBuilder.hpp"

#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace onnx_mlir;

namespace {

using Range = ConstantIntRanges;
using Ranges = ArrayRef<IntegerValueRange>;

Range interval(int64_t lo, int64_t hi, unsigned width = 64) {
  return Range::fromSigned(APInt(width, lo, true), APInt(width, hi, true));
}

class Test {
public:
  DialectRegistry registry;
  MLIRContext context;
  OpBuilder builder;
  OwningOpRef<ModuleOp> module;
  bool good = true;

  Test() : builder(&context) {
    registry.insert<ONNXDialect, func::FuncDialect>();
    registerONNXIntRangeInterfaceExternalModels(registry);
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
    return builder.getNamedAttr(name, builder.getI64IntegerAttr(value));
  }

  NamedAttribute string(StringRef name, StringRef value) {
    return builder.getNamedAttr(name, builder.getStringAttr(value));
  }

  Value constant(RankedTensorType type, ArrayRef<int64_t> values,
      bool disposable = false) {
    SmallVector<APInt> integers;
    auto elementType = cast<IntegerType>(type.getElementType());
    unsigned width = elementType.getWidth();
    bool signedType = !elementType.isUnsigned() && width != 1;
    for (int64_t value : values)
      integers.emplace_back(width, value, signedType);
    ElementsAttr elements = DenseElementsAttr::get(type, integers);
    if (disposable)
      elements =
          OnnxElementsAttrBuilder(&context).toDisposableElementsAttr(elements);
    return make(
        "onnx.Constant", {}, {type}, {builder.getNamedAttr("value", elements)})
        ->getResult(0);
  }

  SmallVector<IntegerValueRange> infer(Operation *op, Ranges ranges) {
    SmallVector<IntegerValueRange> results(op->getNumResults());
    SmallVector<unsigned> calls(op->getNumResults(), 0);
    auto interface = dyn_cast<InferIntRangeInterface>(op);
    if (!interface) {
      llvm::errs() << "Missing interface on " << op->getName() << "\n";
      good = false;
      return results;
    }
    interface.inferResultRangesFromOptional(
        ranges, [&](Value result, const IntegerValueRange &range) {
          unsigned index = cast<OpResult>(result).getResultNumber();
          results[index] = range;
          ++calls[index];
          if (!range.isUninitialized())
            good &= range.getValue().smin().getBitWidth() ==
                    Range::getStorageBitwidth(result.getType());
        });
    for (auto [index, type] : llvm::enumerate(op->getResultTypes())) {
      good &= calls[index] == 1;
      if (!isa<IntegerType>(getElementTypeOrSelf(type)))
        good &= results[index] ==
                IntegerValueRange::getMaxRange(op->getResult(index));
    }
    return results;
  }

  void expect(Operation *op, Ranges inputs, int64_t lo, int64_t hi,
      unsigned result = 0, bool unsignedBounds = false) {
    auto ranges = infer(op, inputs);
    if (ranges[result].isUninitialized()) {
      llvm::errs() << "Uninitialized range for " << op->getName() << "\n";
      good = false;
      return;
    }
    const Range &range = ranges[result].getValue();
    unsigned width = range.smin().getBitWidth();
    const APInt &actualLo = unsignedBounds ? range.umin() : range.smin();
    const APInt &actualHi = unsignedBounds ? range.umax() : range.smax();
    if (actualLo != APInt(width, lo, !unsignedBounds) ||
        actualHi != APInt(width, hi, !unsignedBounds)) {
      llvm::errs() << "Unexpected range for " << op->getName() << ": " << range
                   << "; expected [" << lo << ", " << hi << "]\n";
      good = false;
    }
  }

  void expectFull(Operation *op, Ranges inputs, unsigned result = 0) {
    auto ranges = infer(op, inputs);
    good &=
        ranges[result] == IntegerValueRange::getMaxRange(op->getResult(result));
  }
};

bool registration() {
  MLIRContext context;
  context.loadDialect<ONNXDialect>();
  OpBuilder builder(&context);
  OperationState state(builder.getUnknownLoc(), "onnx.Identity");
  state.addTypes(RankedTensorType::get({4}, builder.getI64Type()));
  auto op = builder.create(state);
  bool good = !isa<InferIntRangeInterface>(op);
  DialectRegistry registry;
  registerONNXIntRangeInterfaceExternalModels(registry);
  context.appendDialectRegistry(registry);
  good &= isa<InferIntRangeInterface>(op);
  op->destroy();
  return good;
}

void movementAndConstants(Test &t) {
  auto type = t.tensor();
  auto data = t.input(type), shape = t.input(t.tensor(64, {1}));
  for (StringRef name : {"onnx.Identity", "onnx.Transpose", "onnx.Flatten"})
    t.expect(t.make(name, {data}, {type}), {interval(-3, 9)}, -3, 9);
  for (StringRef name :
      {"onnx.Reshape", "onnx.Squeeze", "onnx.Unsqueeze", "onnx.Expand",
          "onnx.Tile", "onnx.Gather", "onnx.GatherElements", "onnx.GatherND"})
    t.expect(t.make(name, {data, shape}, {type}),
        {interval(-3, 9), IntegerValueRange()}, -3, 9);
  t.expect(t.make("onnx.Slice", {data, shape, shape, shape, shape}, {type}),
      {interval(-3, 9), IntegerValueRange(), IntegerValueRange(),
          IntegerValueRange(), IntegerValueRange()},
      -3, 9);
  auto split = t.make("onnx.Split", {data, shape}, {type, type});
  t.expect(split, {interval(-3, 9), IntegerValueRange()}, -3, 9, 0);
  t.expect(split, {interval(-3, 9), IntegerValueRange()}, -3, 9, 1);
  auto identity = t.make("onnx.Identity", {data}, {type});
  t.good &= t.infer(identity, {IntegerValueRange()})[0].isUninitialized();

  for (bool disposable : {false, true}) {
    auto value = t.constant(type, {-4, 7, 0, 2}, disposable);
    t.expect(value.getDefiningOp(), {}, -4, 7);
    auto boolean = t.constant(t.tensor(1), {0, 1, 0, 1}, disposable);
    t.expect(boolean.getDefiningOp(), {}, 0, 1, 0, true);
    auto unsignedValue =
        t.constant(t.tensor(64, {2}, true), {-1, -2}, disposable);
    t.expect(unsignedValue.getDefiningOp(), {}, -2, -1, 0, true);
  }
  t.expect(
      t.constant(t.tensor(64, {1000000}), {11}).getDefiningOp(), {}, 11, 11);
  t.expectFull(t.constant(t.tensor(64, {0}), {}).getDefiningOp(), {});
  auto intAttr = t.builder.getNamedAttr("value_int",
      IntegerAttr::get(t.builder.getIntegerType(64, /*isSigned=*/true), 5));
  auto intsAttr =
      t.builder.getNamedAttr("value_ints", t.builder.getI64ArrayAttr({-3, 8}));
  auto emptyIntsAttr =
      t.builder.getNamedAttr("value_ints", t.builder.getI64ArrayAttr({}));
  t.expect(
      t.make("onnx.Constant", {}, {t.tensor(64, {})}, {intAttr}), {}, 5, 5);
  t.expect(
      t.make("onnx.Constant", {}, {t.tensor(64, {2})}, {intsAttr}), {}, -3, 8);
  t.expectFull(
      t.make("onnx.Constant", {}, {t.tensor(64, {0})}, {emptyIntsAttr}), {});
  auto dense64 =
      DenseElementsAttr::get(t.tensor(64, {1}), ArrayRef<int64_t>{5});
  t.expectFull(t.make("onnx.Constant", {}, {t.tensor(32, {1})},
                   {t.builder.getNamedAttr("value", dense64)}),
      {});
  t.expectFull(t.make("onnx.Constant", {}, {t.tensor(32, {})}, {intAttr}), {});
  t.expectFull(
      t.make("onnx.Constant", {}, {t.tensor(32, {2})}, {intsAttr}), {});
}

void arithmetic(Test &t) {
  auto type = t.tensor();
  auto data = t.input(type);
  t.expect(t.make("onnx.Add", {data, data}, {type}),
      {interval(1, 4), interval(2, 3)}, 3, 7);
  t.expect(t.make("onnx.Sub", {data, data}, {type}),
      {interval(-5, 2), interval(1, 3)}, -8, 1);
  t.expect(t.make("onnx.Mul", {data, data}, {type}),
      {interval(-2, 3), interval(2, 4)}, -8, 12);
  t.expect(t.make("onnx.Div", {data, data}, {type}),
      {interval(-12, 12), interval(2, 4)}, -6, 6);
  t.expectFull(t.make("onnx.Div", {data, data}, {type}),
      {interval(-12, 12), interval(-1, 1)});
  t.expect(t.make("onnx.Mod", {data, data}, {type}, {t.integer("fmod", 0)}),
      {interval(-12, 12), interval(2, 5)}, 0, 4);
  t.expect(t.make("onnx.Mod", {data, data}, {type}, {t.integer("fmod", 0)}),
      {interval(-12, 12), interval(-5, -2)}, -4, 0);
  t.expect(t.make("onnx.Mod", {data, data}, {type}, {t.integer("fmod", 0)}),
      {interval(0, 2), interval(5, 5)}, 0, 2);
  t.expect(t.make("onnx.Mod", {data, data}, {type}, {t.integer("fmod", 0)}),
      {interval(1, 2), interval(5, 5)}, 1, 2);
  t.expect(t.make("onnx.Mod", {data, data}, {type}, {t.integer("fmod", 0)}),
      {interval(-2, 0), interval(-5, -5)}, -2, 0);
  t.expect(t.make("onnx.Mod", {data, data}, {type}, {t.integer("fmod", 1)}),
      {interval(-7, -1), interval(3, 3)}, -2, 0);
  t.expectFull(t.make("onnx.Mod", {data, data}, {type}, {t.integer("fmod", 0)}),
      {interval(-12, 12), interval(-2, 2)});
  t.expectFull(t.make("onnx.Mod", {data, data}, {type}, {t.integer("fmod", 0)}),
      {interval(-12, 12), interval(0, 5)});

  auto unsignedType = t.tensor(8, {4}, true);
  auto unsignedData = t.input(unsignedType);
  t.expect(t.make("onnx.Div", {unsignedData, unsignedData}, {unsignedType}),
      {Range::fromUnsigned(APInt(8, 128), APInt(8, 255)), interval(2, 2, 8)},
      64, 127, 0, true);
  t.expect(t.make("onnx.Mod", {unsignedData, unsignedData}, {unsignedType}),
      {Range::fromUnsigned(APInt(8, 0), APInt(8, 255)),
          Range::fromUnsigned(APInt(8, 5), APInt(8, 5))},
      0, 4, 0, true);

  // Enumerate concrete i8 values to check both interpretations of inferred
  // bounds, including arithmetic that crosses the signed or unsigned limit.
  auto smallType = t.tensor(8);
  auto smallData = t.input(smallType);
  const std::pair<int64_t, int64_t> intervals[] = {
      {-128, -120}, {-4, 7}, {120, 127}};
  for (StringRef name : {"onnx.Add", "onnx.Sub", "onnx.Mul"}) {
    auto op = t.make(name, {smallData, smallData}, {smallType});
    for (auto [a, b] : intervals)
      for (auto [c, d] : intervals) {
        auto inferred = t.infer(op, {interval(a, b, 8), interval(c, d, 8)});
        const Range &range = inferred[0].getValue();
        for (int64_t x = a; x <= b; ++x)
          for (int64_t y = c; y <= d; ++y) {
            APInt lhs(8, x, true), rhs(8, y, true);
            APInt value = name == "onnx.Add"   ? lhs + rhs
                          : name == "onnx.Sub" ? lhs - rhs
                                               : lhs * rhs;
            t.good &= value.sge(range.smin()) && value.sle(range.smax()) &&
                      value.uge(range.umin()) && value.ule(range.umax());
          }
      }
  }
  // Wrapping constant sums and differences fold exactly instead of widening.
  t.expect(t.make("onnx.Add", {smallData, smallData}, {smallType}),
      {interval(-128, -128, 8), interval(-128, -128, 8)}, 0, 0);
  t.expect(t.make("onnx.Sub", {smallData, smallData}, {smallType}),
      {interval(0, 0, 8), interval(-128, -128, 8)}, -128, -128);

  auto divisor = t.constant(t.tensor(64, {}), {5});
  auto div = t.make("onnx.Div", {data, divisor}, {type});
  auto mul = t.make("onnx.Mul", {div->getResult(0), divisor}, {type});
  auto remSub = t.make("onnx.Sub", {data, mul->getResult(0)}, {type});
  t.expect(remSub, {interval(0, 100), interval(0, 100)}, 0, 4);
  t.expect(remSub, {interval(0, 2), interval(0, 0)}, 0, 2);
  t.expect(remSub, {interval(1, 2), interval(0, 0)}, 1, 2);
  t.expect(remSub, {interval(10, 20), interval(0, 0)}, 10, 20);
  t.expect(remSub, {interval(-5, 100), interval(0, 100)}, -105, 100);
  for (int64_t bad : {-5, 0}) {
    auto badDivisor = t.constant(t.tensor(64, {}), {bad});
    auto badDiv = t.make("onnx.Div", {data, badDivisor}, {type});
    auto badMul =
        t.make("onnx.Mul", {badDiv->getResult(0), badDivisor}, {type});
    t.expect(t.make("onnx.Sub", {data, badMul->getResult(0)}, {type}),
        {interval(0, 100), interval(0, 100)}, -100, 100);
  }
  auto otherDivisor = t.constant(t.tensor(64, {}), {5});
  auto mismatchMul =
      t.make("onnx.Mul", {div->getResult(0), otherDivisor}, {type});
  t.expect(t.make("onnx.Sub", {data, mismatchMul->getResult(0)}, {type}),
      {interval(0, 100), interval(0, 100)}, -100, 100);
}

void joinsAndUnary(Test &t) {
  auto type = t.tensor();
  auto data = t.input(type), missing = t.none();
  for (StringRef name : {"onnx.Min", "onnx.Max"})
    t.expect(t.make(name, {data, data, data}, {type}),
        {interval(-3, 5), interval(2, 9), interval(0, 6)},
        name == "onnx.Min" ? -3 : 2, name == "onnx.Min" ? 5 : 9);
  t.expect(t.make("onnx.Concat", {data, data}, {type}),
      {interval(-3, 5), interval(8, 9)}, -3, 9);
  for (StringRef name : {"onnx.Min", "onnx.Max", "onnx.Concat"})
    t.expectFull(t.make(name, {}, {type}), {});
  t.expect(t.make("onnx.Where", {t.input(t.tensor(1)), data, data}, {type}),
      {IntegerValueRange(), interval(-3, 5), interval(8, 9)}, -3, 9);
  for (StringRef reduction : {"none", "min", "max", "add", "mul"}) {
    auto scatter = t.make("onnx.ScatterElements", {data, data, data}, {type},
        {t.string("reduction", reduction)});
    if (reduction == "add" || reduction == "mul")
      t.expectFull(
          scatter, {interval(-3, 5), IntegerValueRange(), interval(8, 9)});
    else
      t.expect(scatter, {interval(-3, 5), IntegerValueRange(), interval(8, 9)},
          -3, 9);
  }
  t.expect(t.make("onnx.Abs", {data}, {type}), {interval(-4, 7)}, 0, 7);
  t.expect(t.make("onnx.Abs", {data}, {type}), {interval(-7, -4)}, 4, 7);
  t.expectFull(t.make("onnx.Abs", {data}, {type}), {interval(INT64_MIN, -1)});
  t.expect(t.make("onnx.Sign", {data}, {type}), {interval(-4, 7)}, -1, 1);
  auto unsignedType = t.tensor(8, {4}, true);
  auto unsignedData = t.input(unsignedType);
  t.expect(t.make("onnx.Abs", {unsignedData}, {unsignedType}),
      {Range::fromUnsigned(APInt(8, 128), APInt(8, 250))}, 128, 250, 0, true);
  t.expect(t.make("onnx.Sign", {unsignedData}, {unsignedType}),
      {Range::fromUnsigned(APInt(8, 0), APInt(8, 5))}, 0, 1, 0, true);
  t.expect(t.make("onnx.Sign", {unsignedData}, {unsignedType}),
      {Range::fromUnsigned(APInt(8, 3), APInt(8, 5))}, 1, 1, 0, true);
  t.expect(t.make("onnx.Clip", {data, missing, data}, {type}),
      {interval(-10, 20), IntegerValueRange(), interval(5, 5)}, -10, 5);
  t.expect(t.make("onnx.Clip", {data, data, missing}, {type}),
      {interval(-10, 20), interval(-3, -3), IntegerValueRange()}, -3, 20);
  t.expect(t.make("onnx.Pad", {data, data, missing, missing}, {type},
               {t.string("mode", "constant")}),
      {interval(2, 7), IntegerValueRange(), IntegerValueRange(),
          IntegerValueRange()},
      0, 7);
  t.expect(t.make("onnx.Pad", {data, data, data, missing}, {type},
               {t.string("mode", "constant")}),
      {interval(2, 7), IntegerValueRange(), interval(-9, -9),
          IntegerValueRange()},
      -9, 7);
  for (StringRef mode : {"reflect", "edge", "wrap"})
    t.expect(t.make("onnx.Pad", {data, data, missing, missing}, {type},
                 {t.string("mode", mode)}),
        {interval(2, 7), IntegerValueRange(), IntegerValueRange(),
            IntegerValueRange()},
        2, 7);
  t.expectFull(t.make("onnx.Pad", {data, data, missing, missing}, {type},
                   {t.string("mode", "unknown")}),
      {interval(2, 7), IntegerValueRange(), IntegerValueRange(),
          IntegerValueRange()});
  for (StringRef name : {"onnx.Equal", "onnx.Less", "onnx.LessOrEqual",
           "onnx.Greater", "onnx.GreaterOrEqual"})
    t.expect(t.make(name, {data, data}, {t.tensor(1)}),
        {IntegerValueRange(), IntegerValueRange()}, 0, 1, 0, true);

  auto small = t.input(t.tensor(8));
  t.expect(t.make("onnx.Cast", {small}, {type}, {t.integer("to", 7)}),
      {interval(-4, 3, 8)}, -4, 3);
  auto unsignedSmall = t.input(t.tensor(8, {4}, true));
  t.expect(t.make("onnx.Cast", {unsignedSmall}, {type}, {t.integer("to", 7)}),
      {Range::fromUnsigned(APInt(8, 128), APInt(8, 255))}, 128, 255);
  t.expect(t.make("onnx.Cast", {data}, {t.tensor(8)}, {t.integer("to", 3)}),
      {interval(200, 200)}, -56, -56);
  t.expect(t.make("onnx.Cast", {data}, {t.tensor(1)}, {t.integer("to", 9)}),
      {interval(-5, 5)}, 0, 1, 0, true);
  t.expect(
      t.make("onnx.Cast", {unsignedSmall}, {t.tensor(8)}, {t.integer("to", 3)}),
      {Range::fromUnsigned(APInt(8, 200), APInt(8, 200))}, -56, -56);
  auto floatData = t.input(RankedTensorType::get({4}, t.builder.getF32Type()));
  t.expectFull(t.make("onnx.Cast", {floatData}, {type}, {t.integer("to", 7)}),
      {IntegerValueRange()});
}

void shapeBoundsAndReductions(Test &t) {
  auto floats = RankedTensorType::get({2, 7}, t.builder.getF32Type());
  auto data = t.input(floats), k = t.input(t.tensor(64, {1}));
  auto topk = t.make("onnx.TopK", {data, k}, {floats, t.tensor(64, {2, 7})},
      {t.integer("axis", -1)});
  t.expect(topk, {IntegerValueRange(), IntegerValueRange()}, 0, 6, 1);
  auto intData = t.input(t.tensor(64, {2, 7}));
  auto intTopk = t.make("onnx.TopK", {intData, k},
      {t.tensor(64, {2, 7}), t.tensor(64, {2, 7})}, {t.integer("axis", -1)});
  t.expect(intTopk, {interval(-3, 9), IntegerValueRange()}, -3, 9, 0);
  t.expect(intTopk, {interval(-3, 9), IntegerValueRange()}, 0, 6, 1);
  for (StringRef name : {"onnx.ArgMax", "onnx.ArgMin"})
    t.expect(
        t.make(name, {data}, {t.tensor(64, {2, 1})}, {t.integer("axis", -1)}),
        {IntegerValueRange()}, 0, 6);
  auto dynamic = t.input(t.tensor(64, {2, ShapedType::kDynamic}));
  t.expectFull(
      t.make("onnx.ArgMax", {dynamic}, {t.tensor()}, {t.integer("axis", -1)}),
      {IntegerValueRange()});

  auto input = t.input(t.tensor(64, {ShapedType::kDynamic, 3}));
  auto axes = t.constant(t.tensor(64, {2}), {-1, -1});
  auto resultType = t.tensor(64, {ShapedType::kDynamic, 1});
  t.expect(t.make("onnx.ReduceSum", {input, axes}, {resultType}),
      {interval(1, 2), IntegerValueRange()}, 3, 6);
  for (StringRef name : {"onnx.ReduceMax", "onnx.ReduceMin"})
    t.expect(t.make(name, {input, axes}, {resultType}),
        {interval(-4, 7), IntegerValueRange()}, -4, 7);
  auto empty = t.input(t.tensor(64, {ShapedType::kDynamic, 0}));
  t.expect(t.make("onnx.ReduceSum", {empty, axes}, {resultType}),
      {IntegerValueRange(), IntegerValueRange()}, 0, 0);
  t.expectFull(t.make("onnx.ReduceMax", {empty, axes}, {resultType}),
      {interval(-4, 7), IntegerValueRange()});
  auto unknownAxes = t.input(t.tensor(64, {1}));
  t.expectFull(t.make("onnx.ReduceSum", {input, unknownAxes}, {resultType}),
      {interval(1, 2), IntegerValueRange()});
  auto small = t.input(t.tensor(8, {3}));
  t.expectFull(t.make("onnx.ReduceSum", {small, axes}, {t.tensor(8, {1})}),
      {interval(100, 120, 8), IntegerValueRange()});
  t.expect(t.make("onnx.ReduceSum", {input, t.none()}, {resultType},
               {t.integer("noop_with_empty_axes", 1)}),
      {interval(1, 2), IntegerValueRange()}, 1, 2);
  auto unsignedSmall = t.input(t.tensor(8, {3}, true));
  t.expect(
      t.make("onnx.ReduceSum", {unsignedSmall, axes}, {t.tensor(8, {1}, true)}),
      {Range::fromUnsigned(APInt(8, 1), APInt(8, 2)), IntegerValueRange()}, 3,
      6, 0, true);
  t.expectFull(
      t.make("onnx.ReduceSum", {unsignedSmall, axes}, {t.tensor(8, {1}, true)}),
      {Range::fromUnsigned(APInt(8, 100), APInt(8, 120)), IntegerValueRange()});
  t.expectFull(
      t.make("onnx.ReduceSum", {dynamic, axes}, {t.tensor(64, {2, 1})}),
      {interval(1, 2), IntegerValueRange()});
  auto static2x3 = t.input(t.tensor(64, {2, 3}));
  t.expect(t.make("onnx.ReduceSum", {static2x3, t.none()}, {t.tensor(64, {})},
               {t.integer("noop_with_empty_axes", 0)}),
      {interval(1, 2), IntegerValueRange()}, 6, 12);
}

void directInferResultRanges(Test &t) {
  auto type = t.tensor();
  auto data = t.input(type);
  auto add = t.make("onnx.Add", {data, data}, {type});
  unsigned addCalls = 0;
  cast<InferIntRangeInterface>(add).inferResultRanges(
      {interval(1, 4), interval(2, 3)}, [&](Value result, const Range &range) {
        ++addCalls;
        t.good &= result == add->getResult(0) && range.smin() == APInt(64, 3) &&
                  range.smax() == APInt(64, 7);
      });
  t.good &= addCalls == 1;

  auto floats = RankedTensorType::get({2, 7}, t.builder.getF32Type());
  auto fdata = t.input(floats), k = t.input(t.tensor(64, {1}));
  auto topk = t.make("onnx.TopK", {fdata, k}, {floats, t.tensor(64, {2, 7})},
      {t.integer("axis", -1)});
  SmallVector<unsigned> topkCalls(2, 0);
  Range floatMax = IntegerValueRange::getMaxRange(fdata).getValue();
  cast<InferIntRangeInterface>(topk).inferResultRanges(
      {floatMax, Range::maxRange(64)}, [&](Value result, const Range &range) {
        unsigned idx = cast<OpResult>(result).getResultNumber();
        ++topkCalls[idx];
        if (idx == 0)
          t.good &= range == floatMax;
        else
          t.good &=
              range.smin() == APInt(64, 0) && range.smax() == APInt(64, 6);
      });
  t.good &= topkCalls[0] == 1 && topkCalls[1] == 1;
}

bool solverIntegration(Test &t) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @ranges(%x: tensor<2x7xf32>) -> tensor<2x1xi64> {
      %k = "onnx.Constant"() {value = dense<1> : tensor<1xi64>}
        : () -> tensor<1xi64>
      %values, %indices = "onnx.TopK"(%x, %k) {axis = -1 : si64}
        : (tensor<2x7xf32>, tensor<1xi64>) -> (tensor<2x1xf32>, tensor<2x1xi64>)
      %one = "onnx.Constant"() {value = dense<1> : tensor<2x1xi64>}
        : () -> tensor<2x1xi64>
      %sum = "onnx.Add"(%indices, %one)
        : (tensor<2x1xi64>, tensor<2x1xi64>) -> tensor<2x1xi64>
      return %sum : tensor<2x1xi64>
    }
  )mlir",
      &t.context);
  if (!module)
    return false;
  DataFlowSolver solver;
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<dataflow::IntegerRangeAnalysis>();
  if (failed(solver.initializeAndRun(*module)))
    return false;
  auto function = *module->getOps<func::FuncOp>().begin();
  auto result =
      cast<func::ReturnOp>(function.front().getTerminator()).getOperand(0);
  Value values =
      result.getDefiningOp()->getOperand(0).getDefiningOp()->getResult(0);
  auto valuesState =
      solver.lookupState<dataflow::IntegerValueRangeLattice>(values);
  auto state = solver.lookupState<dataflow::IntegerValueRangeLattice>(result);
  return valuesState &&
         valuesState->getValue() == IntegerValueRange::getMaxRange(values) &&
         state && !state->getValue().isUninitialized() &&
         state->getValue().getValue().smin() == APInt(64, 1) &&
         state->getValue().getValue().smax() == APInt(64, 7);
}

} // namespace

int main() {
  Test test;
  test.good &= registration();
  movementAndConstants(test);
  arithmetic(test);
  joinsAndUnary(test);
  shapeBoundsAndReductions(test);
  directInferResultRanges(test);
  test.good &= solverIntegration(test);
  if (!test.good)
    llvm::errs() << "ONNX integer range inference tests failed\n";
  return !test.good;
}
