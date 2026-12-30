/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/BackwardIntRangeAnalysis.hpp"
#include "src/Dialect/ONNX/BackwardIntRangeInterface.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"

#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace onnx_mlir;

namespace {

ConstantIntRanges sInterval(int64_t lo, int64_t hi) {
  return ConstantIntRanges::fromSigned(
      APInt(64, lo, true), APInt(64, hi, true));
}

class Test {
public:
  Test() {
    DialectRegistry registry;
    registry.insert<ONNXDialect, func::FuncDialect>();
    registerONNXAllIntRangeInterfaceExternalModels(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  void check(bool cond, StringRef msg) {
    if (!cond) {
      llvm::errs() << "FAILED: " << msg << "\n";
      good = false;
    }
  }

  MLIRContext context;
  bool good = true;
};

void largeTensorInfeasibility(Test &t) {
  Block block;
  Type elementType = IntegerType::get(&t.context, 32);
  Location loc = UnknownLoc::get(&t.context);
  // The product of the first two dimensions exceeds INT64_MAX.
  constexpr int64_t outerDim = int64_t{1} << 32;
  constexpr int64_t innerDim = int64_t{1} << 31;
  Value empty = block.addArgument(
      RankedTensorType::get({outerDim, innerDim, 0}, elementType), loc);
  Value nonEmpty = block.addArgument(
      RankedTensorType::get({outerDim, innerDim}, elementType), loc);

  const auto zero = ConstantIntRanges::constant(APInt(32, 0));
  const auto one = ConstantIntRanges::constant(APInt(32, 1));
  BackwardIntRangeAnalysis analysis(block);
  analysis.seed(empty, zero);
  analysis.seed(empty, one);
  t.check(analysis.getState(empty).isEmpty() && !analysis.isInfeasible(empty) &&
              !analysis.hasInfeasibleValues(),
      "large empty tensor can satisfy disjoint element bounds");

  analysis.seed(nonEmpty, zero);
  analysis.seed(nonEmpty, one);
  t.check(analysis.getState(nonEmpty).isEmpty() &&
              analysis.isInfeasible(nonEmpty) && analysis.hasInfeasibleValues(),
      "large non-empty tensor cannot satisfy disjoint element bounds");
}

void driverPropagation(Test &t) {
  // 1. Classic chain: Reshape(Add(%x, 5)) with output in [10, 20] => %x in
  // [5, 15].
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @chain(%x: tensor<4xi64>) -> tensor<2x2xi64> {
        %c5 = "onnx.Constant"() {value = dense<5> : tensor<i64>} : () -> tensor<i64>
        %p = "onnx.Add"(%x, %c5) : (tensor<4xi64>, tensor<i64>) -> tensor<4xi64>
        %shape = "onnx.Constant"() {value = dense<[2, 2]> : tensor<2xi64>} : () -> tensor<2xi64>
        %v = "onnx.Reshape"(%p, %shape) : (tensor<4xi64>, tensor<2xi64>) -> tensor<2x2xi64>
        return %v : tensor<2x2xi64>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse chain module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Block &block = fn.front();
    Value x = block.getArgument(0);
    Value v = cast<func::ReturnOp>(block.getTerminator()).getOperand(0);
    Value p = v.getDefiningOp()->getOperand(0);

    BackwardIntRangeAnalysis analysis(block);
    analysis.seed(v, sInterval(10, 20));
    t.check(!analysis.reachedFixedPoint(), "seeded chain has pending work");
    t.check(analysis.solve() && analysis.reachedFixedPoint(),
        "chain reaches fixed point");

    auto pRange = analysis.getRange(p);
    auto xRange = analysis.getRange(x);
    t.check(pRange && pRange->smin() == APInt(64, 10, true) &&
                pRange->smax() == APInt(64, 20, true),
        "Reshape backward propagation");
    t.check(xRange && xRange->smin() == APInt(64, 5, true) &&
                xRange->smax() == APInt(64, 15, true),
        "Add backward propagation through Reshape");
    t.check(!analysis.hasInfeasibleValues(), "chain has no infeasible values");
  }

  // 2. Multi-consumer intersection and cross-operand dependency rescheduling:
  // %y = Add(%a, %b) is seeded first while %b is unknown; %c = Identity(%b)
  // refines %b -> re-schedules Add -> refines %a!
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @cross_operand(%a: tensor<4xi64>, %b: tensor<4xi64>)
          -> (tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) {
        %y = "onnx.Add"(%a, %b) : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
        %c = "onnx.Identity"(%b) : (tensor<4xi64>) -> tensor<4xi64>
        %c2 = "onnx.Constant"() {value = dense<2> : tensor<i64>} : () -> tensor<i64>
        %z = "onnx.Sub"(%a, %c2) : (tensor<4xi64>, tensor<i64>) -> tensor<4xi64>
        return %y, %c, %z : tensor<4xi64>, tensor<4xi64>, tensor<4xi64>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse cross_operand module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Block &block = fn.front();
    Value a = block.getArgument(0);
    Value b = block.getArgument(1);
    auto ret = cast<func::ReturnOp>(block.getTerminator());
    Value y = ret.getOperand(0);
    Value c = ret.getOperand(1);
    Value z = ret.getOperand(2);

    BackwardIntRangeAnalysis analysis(block);
    // Seed y=[10, 20] before b is known, then seed c=[2, 4] and z=[8, 12]
    // (which constrains a in [10, 14] and intersects with y-b=[6, 18]).
    analysis.seed(y, sInterval(10, 20));
    analysis.seed(c, sInterval(2, 4));
    analysis.seed(z, sInterval(8, 12));
    analysis.solve();

    auto aRange = analysis.getRange(a);
    auto bRange = analysis.getRange(b);
    t.check(bRange && bRange->smin() == APInt(64, 2, true) &&
                bRange->smax() == APInt(64, 4, true),
        "b refined via Identity");
    t.check(aRange && aRange->smin() == APInt(64, 10, true) &&
                aRange->smax() == APInt(64, 14, true),
        "a refined via Add(y, b) intersected with Sub(a, 2)");

    // Also test pure cross-operand inference without z constraining a.
    BackwardIntRangeAnalysis pureCross(block);
    pureCross.seed(y, sInterval(10, 20));
    pureCross.seed(c, sInterval(2, 4));
    pureCross.solve();
    auto aOnly = pureCross.getRange(a);
    t.check(aOnly && aOnly->smin() == APInt(64, 6, true) &&
                aOnly->smax() == APInt(64, 18, true),
        "Add re-scheduled when b became known");
  }

  // 3. Incompatible intersection marks only the conflicting value Empty while
  // unrelated values continue refining cleanly.
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @conflict(%x: tensor<4xi64>, %u: tensor<4xi64>)
          -> (tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) {
        %x1 = "onnx.Identity"(%x) : (tensor<4xi64>) -> tensor<4xi64>
        %x2 = "onnx.Identity"(%x) : (tensor<4xi64>) -> tensor<4xi64>
        %u1 = "onnx.Identity"(%u) : (tensor<4xi64>) -> tensor<4xi64>
        return %x1, %x2, %u1 : tensor<4xi64>, tensor<4xi64>, tensor<4xi64>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse conflict module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Block &block = fn.front();
    Value x = block.getArgument(0);
    Value u = block.getArgument(1);
    auto ret = cast<func::ReturnOp>(block.getTerminator());

    BackwardIntRangeAnalysis analysis(block);
    analysis.seed(ret.getOperand(0), sInterval(0, 5));
    analysis.seed(ret.getOperand(1), sInterval(10, 20));
    analysis.seed(ret.getOperand(2), sInterval(3, 7));
    analysis.solve();

    t.check(analysis.isInfeasible(x) && analysis.hasInfeasibleValues(),
        "conflicting consumer seeds mark x infeasible");
    t.check(!analysis.getRange(x).has_value(),
        "infeasible value has no numeric range");
    auto uRange = analysis.getRange(u);
    t.check(uRange && uRange->smin() == APInt(64, 3, true) &&
                uRange->smax() == APInt(64, 7, true),
        "unrelated value still refines when another value is infeasible");
  }

  // 4. Cyclic cross-operand narrowing terminates under maxRefinementsPerValue.
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @cycle(%a: tensor<4xi64>, %b: tensor<4xi64>)
          -> (tensor<4xi64>, tensor<4xi64>) {
        %d1 = "onnx.Sub"(%a, %b) : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
        %d2 = "onnx.Sub"(%b, %a) : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
        return %d1, %d2 : tensor<4xi64>, tensor<4xi64>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse cycle module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Block &block = fn.front();
    Value a = block.getArgument(0);
    Value b = block.getArgument(1);
    auto ret = cast<func::ReturnOp>(block.getTerminator());

    BackwardIntRangeAnalysisOptions opts;
    opts.maxRefinementsPerValue = 8;
    BackwardIntRangeAnalysis analysis(block, opts);
    analysis.seed(a, sInterval(0, 100000));
    analysis.seed(b, sInterval(0, 100000));
    // Unsatisfiable in exact integers (a - b >= 1 and b - a >= 1), would
    // narrow by 1 per step without a cap.
    analysis.seed(ret.getOperand(0), sInterval(1, 100000));
    analysis.seed(ret.getOperand(1), sInterval(1, 100000));
    t.check(!analysis.solve() && !analysis.reachedFixedPoint(),
        "cyclic narrowing reports refinement cap hit");
    auto aRange = analysis.getRange(a);
    t.check(aRange.has_value() && aRange->smin().sgt(APInt(64, 0, true)),
        "cyclic narrowing terminates with tightened sound range");
  }

  // 5. Empty propagates backward through dynamic intermediates regardless of
  // seed/solve order, exposing infeasibility on a statically non-empty source.
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @empty_prop(%x: tensor<4xi64>)
          -> (tensor<?xi64>, tensor<?xi64>, tensor<?xi64>) {
        %m = "onnx.Identity"(%x) : (tensor<4xi64>) -> tensor<?xi64>
        %y1 = "onnx.Identity"(%m) : (tensor<?xi64>) -> tensor<?xi64>
        %y2 = "onnx.Identity"(%m) : (tensor<?xi64>) -> tensor<?xi64>
        %a = "onnx.Abs"(%m) : (tensor<?xi64>) -> tensor<?xi64>
        return %y1, %y2, %a : tensor<?xi64>, tensor<?xi64>, tensor<?xi64>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse empty_prop module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Block &block = fn.front();
    Value x = block.getArgument(0);
    auto ret = cast<func::ReturnOp>(block.getTerminator());
    Value y1 = ret.getOperand(0);
    Value y2 = ret.getOperand(1);
    Value absOut = ret.getOperand(2);
    Value m = y1.getDefiningOp()->getOperand(0);

    // Order A: both conflicting consumer seeds applied before solve().
    BackwardIntRangeAnalysis bothBefore(block);
    bothBefore.seed(y1, sInterval(0, 5));
    bothBefore.seed(y2, sInterval(10, 20));
    t.check(bothBefore.solve(), "empty propagation reaches fixed point");
    t.check(bothBefore.getState(m).isEmpty() && !bothBefore.isInfeasible(m),
        "dynamic intermediate is Empty without proving infeasibility on "
        "itself");
    t.check(bothBefore.getState(x).isEmpty() && bothBefore.isInfeasible(x) &&
                bothBefore.hasInfeasibleValues(),
        "Empty propagates through dynamic Identity to statically non-empty x");

    // Order B: interleaved solve() between seeds produces the same result.
    BackwardIntRangeAnalysis interleaved(block);
    interleaved.seed(y1, sInterval(0, 5));
    t.check(interleaved.solve(), "first solve reaches fixed point");
    interleaved.seed(y2, sInterval(10, 20));
    t.check(interleaved.solve(), "second solve reaches fixed point");
    t.check(interleaved.getState(x).isEmpty() && interleaved.isInfeasible(x) &&
                interleaved.hasInfeasibleValues(),
        "interleaved solve discovers infeasibility on x");

    // Order C: single seed causing Abs to report std::nullopt propagates Empty.
    BackwardIntRangeAnalysis fromAbs(block);
    fromAbs.seed(absOut, sInterval(-10, -1));
    t.check(fromAbs.solve(), "Abs empty propagation reaches fixed point");
    t.check(fromAbs.getState(m).isEmpty() && fromAbs.getState(x).isEmpty() &&
                fromAbs.isInfeasible(x) && fromAbs.hasInfeasibleValues(),
        "Abs std::nullopt propagates through dynamic Identity to x");
  }

  // 6. Multi-result Split with Empty slices and full-range filtering on Min.
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @split_and_min(%x: tensor<4xi64>, %a: tensor<4xi64>, %b: tensor<4xi64>)
          -> (tensor<?xi64>, tensor<?xi64>, tensor<4xi64>) {
        %none = "onnx.NoValue"() {value} : () -> none
        %s0, %s1 = "onnx.Split"(%x, %none) {axis = 0 : si64}
          : (tensor<4xi64>, none) -> (tensor<?xi64>, tensor<?xi64>)
        %mn = "onnx.Min"(%a, %b) : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
        return %s0, %s1, %mn : tensor<?xi64>, tensor<?xi64>, tensor<4xi64>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse split_and_min module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Block &block = fn.front();
    Value x = block.getArgument(0);
    Value a = block.getArgument(1);
    Value b = block.getArgument(2);
    auto ret = cast<func::ReturnOp>(block.getTerminator());
    Value s0 = ret.getOperand(0);
    Value s1 = ret.getOperand(1);
    Value mn = ret.getOperand(2);

    // One Empty slice + one bounded slice -> input inherits bounded slice.
    BackwardIntRangeAnalysis mixedSplit(block);
    mixedSplit.seed(s0, sInterval(0, 5));
    mixedSplit.seed(s0, sInterval(10, 20)); // s0 -> Empty
    mixedSplit.seed(s1, sInterval(3, 7));
    t.check(mixedSplit.solve(), "mixed Split reaches fixed point");
    auto xRange = mixedSplit.getRange(x);
    t.check(xRange && xRange->smin() == APInt(64, 3, true) &&
                xRange->smax() == APInt(64, 7, true) &&
                !mixedSplit.hasInfeasibleValues(),
        "Split omits Empty slice from union");

    // Full-range candidates (from Min with smin == INT64_MIN or direct seed)
    // are ignored so operands remain Unknown.
    BackwardIntRangeAnalysis fullMin(block);
    t.check(!fullMin.seed(a, ConstantIntRanges::maxRange(64)),
        "seeding full-width range is a no-op");
    fullMin.seed(mn, ConstantIntRanges::fromSigned(
                         APInt::getSignedMinValue(64), APInt(64, 10, true)));
    t.check(fullMin.solve(), "Min with full-width candidate finishes");
    t.check(fullMin.getState(a).isUnknown() && fullMin.getState(b).isUnknown(),
        "full-width candidate from Min does not pollute operands");
  }

  // 7. Constant seeding, cap accounting without unqueued dependents, and Mul.
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @const_and_mul(%x: tensor<4xi8>) -> (tensor<4xi8>, tensor<i8>) {
        %c2 = "onnx.Constant"() {value = dense<2> : tensor<i8>} : () -> tensor<i8>
        %p = "onnx.Mul"(%x, %c2) : (tensor<4xi8>, tensor<i8>) -> tensor<4xi8>
        return %p, %c2 : tensor<4xi8>, tensor<i8>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse const_and_mul module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Block &block = fn.front();
    Value x = block.getArgument(0);
    auto ret = cast<func::ReturnOp>(block.getTerminator());
    Value p = ret.getOperand(0);
    Value c2 = ret.getOperand(1);

    // Multiple seeds before solve() do not spuriously hit maxRefinements = 1.
    BackwardIntRangeAnalysisOptions tightCap;
    tightCap.maxRefinementsPerValue = 1;
    BackwardIntRangeAnalysis mulAnalysis(block, tightCap);
    t.check(mulAnalysis.seed(c2, ConstantIntRanges::fromSigned(
                                     APInt(8, 0, true), APInt(8, 10, true))),
        "lazy constant seeding counts as a seed change");
    mulAnalysis.seed(p,
        ConstantIntRanges::fromSigned(APInt(8, 6, true), APInt(8, 10, true)));
    mulAnalysis.seed(
        p, ConstantIntRanges::fromSigned(APInt(8, 8, true), APInt(8, 8, true)));
    t.check(mulAnalysis.solve() && mulAnalysis.reachedFixedPoint(),
        "multiple pre-solve seeds do not falsely hit refinement cap");
    auto xRange = mulAnalysis.getRange(x);
    t.check(xRange && xRange->smin() == APInt(8, -124, true) &&
                xRange->smax() == APInt(8, 4, true),
        "Mul backward propagation through driver refines x");

    // Conflicting seed on a constant marks it infeasible.
    BackwardIntRangeAnalysis conflictConst(block);
    conflictConst.seed(c2,
        ConstantIntRanges::fromSigned(APInt(8, 5, true), APInt(8, 10, true)));
    t.check(
        conflictConst.isInfeasible(c2) && conflictConst.hasInfeasibleValues(),
        "conflicting seed on constant marks it infeasible");

    // A full-width constant remains Unknown when cached during visits and can
    // still be narrowed by a later explicit seed.
    auto fullConstMod = parseSourceString<ModuleOp>(R"mlir(
      func.func @full_const(%x: tensor<2xi8>) -> (tensor<2xi8>, tensor<2xi8>) {
        %c = "onnx.Constant"() {value = dense<[-128, 127]> : tensor<2xi8>}
          : () -> tensor<2xi8>
        %s = "onnx.Add"(%x, %c) : (tensor<2xi8>, tensor<2xi8>) -> tensor<2xi8>
        return %s, %c : tensor<2xi8>, tensor<2xi8>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(fullConstMod), "parse full_const module");
    auto fullConstFn = *fullConstMod->getOps<func::FuncOp>().begin();
    Block &fullConstBlock = fullConstFn.front();
    auto fullConstRet = cast<func::ReturnOp>(fullConstBlock.getTerminator());
    Value fullSum = fullConstRet.getOperand(0);
    Value fullC = fullConstRet.getOperand(1);
    BackwardIntRangeAnalysis fullConstAnalysis(fullConstBlock);
    fullConstAnalysis.seed(fullSum,
        ConstantIntRanges::fromSigned(APInt(8, 0, true), APInt(8, 10, true)));
    t.check(fullConstAnalysis.solve() &&
                fullConstAnalysis.getState(fullC).isUnknown() &&
                !fullConstAnalysis.getRange(fullC).has_value(),
        "full-width constant stays Unknown after visit");
    t.check(fullConstAnalysis.seed(
                fullC, ConstantIntRanges::fromSigned(
                           APInt(8, 1, true), APInt(8, 2, true))),
        "cached full-width constant still accepts later explicit seed");
    t.check(fullConstAnalysis.solve(),
        "solve succeeds after seeding cached full-width constant");
    auto fullXRange = fullConstAnalysis.getRange(fullConstBlock.getArgument(0));
    t.check(fullXRange && fullXRange->smin() == APInt(8, -2, true) &&
                fullXRange->smax() == APInt(8, 9, true),
        "later seed on cached full-width constant refines Add sibling");
  }
}

void forwardAndBackwardIntegration(Test &t) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    func.func @fwd_bwd(%scores: tensor<2x7xf32>, %offset: tensor<2x1xi64>)
        -> tensor<2x1xi64> {
      %k = "onnx.Constant"() {value = dense<1> : tensor<1xi64>}
        : () -> tensor<1xi64>
      %values, %indices = "onnx.TopK"(%scores, %k) {axis = -1 : si64}
        : (tensor<2x7xf32>, tensor<1xi64>) -> (tensor<2x1xf32>, tensor<2x1xi64>)
      %sum = "onnx.Add"(%offset, %indices)
        : (tensor<2x1xi64>, tensor<2x1xi64>) -> tensor<2x1xi64>
      return %sum : tensor<2x1xi64>
    }
  )mlir",
      &t.context);
  t.check(static_cast<bool>(mod), "parse fwd_bwd module");

  // Forward MLIR IntegerRangeAnalysis infers %indices in [0, 6].
  DataFlowSolver solver;
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<dataflow::IntegerRangeAnalysis>();
  t.check(succeeded(solver.initializeAndRun(*mod)), "run forward solver");

  auto fn = *mod->getOps<func::FuncOp>().begin();
  Block &block = fn.front();
  Value offset = block.getArgument(1);
  Value sum = cast<func::ReturnOp>(block.getTerminator()).getOperand(0);

  BackwardIntRangeAnalysis backward(block);
  backward.seedFromLookup([&](Value v) -> IntegerValueRange {
    if (const auto *lattice =
            solver.lookupState<dataflow::IntegerValueRangeLattice>(v))
      return lattice->getValue();
    return IntegerValueRange();
  });
  // Consumer establishes %sum in [10, 20]; combined with forward %indices in
  // [0, 6], backward refinement derives %offset in [4, 20].
  backward.seed(sum, sInterval(10, 20));
  backward.solve();

  auto offsetRange = backward.getRange(offset);
  t.check(offsetRange && offsetRange->smin() == APInt(64, 4, true) &&
              offsetRange->smax() == APInt(64, 20, true),
      "forward TopK index bounds + backward Add seed refine %offset to [4, "
      "20]");
}

} // namespace

int main() {
  Test test;
  largeTensorInfeasibility(test);
  driverPropagation(test);
  forwardAndBackwardIntegration(test);
  if (!test.good)
    llvm::errs() << "ONNX backward integer range analysis tests failed\n";
  return !test.good;
}
