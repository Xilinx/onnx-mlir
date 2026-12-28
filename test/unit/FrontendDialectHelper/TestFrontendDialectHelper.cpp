/*
 * SPDX-License-Identifier: Apache-2.0
 */

//====================-- TestFrontendDialectHelper.cpp --=====================//
//
// Copyright 2026 AMD.
//
// Tests for FrontendDialectHelper.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "onnx/onnx_pb.h"
#include "src/Builder/FrontendDialectHelper.hpp"
#include "src/Builder/FrontendDialectTransformer.hpp"
#include "src/Dialect/ONNX/ElementsAttr/ElementsAttrBuilder.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Support/SmallInt.hpp"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <thread>
#include <vector>

using namespace mlir;
using namespace onnx_mlir;

// The tag onnxruntime uses to indicate the external_data "location" points to
// an in-memory address rather than a file (see FrontendDialectHelper.cpp).
static constexpr const char *kInMemoryLocationTag = "*/_ORT_MEM_ADDR_/*";

class FrontendDialectHelperTest {
private:
  MLIRContext ctx;

  // Shared test vector for float tests.
  static constexpr float kFloatTestData[] = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  static constexpr size_t kFloatTestNumElements = 6;

  // Bool test data: stored as 1 byte per element (NOT bit-packed).
  // ONNX spec (raw_data field): "Boolean type MUST be written one byte per
  // tensor element (00000001 for true, 00000000 for false)."
  // External data uses the same byte layout as raw_data.
  static constexpr bool kBoolTestData[] = {
      true, false, true, true, false, false};
  static constexpr size_t kBoolTestNumElements = 6;
  // Raw bytes: 1 byte per bool (0x01 = true, 0x00 = false), not bit-packed.
  static constexpr uint8_t kBoolRawBytes[] = {
      0x01, 0x00, 0x01, 0x01, 0x00, 0x00};

  // INT4 test data: signed 4-bit integers in range [-8, 7].
  // Expected element values (widened to int8_t for comparison).
  static constexpr int8_t kInt4TestValues[] = {-8, 7, -1, 0, 3, -4};
  static constexpr size_t kInt4TestNumElements = 6;
  // ONNX packs 2 int4 values per byte: first element in 4 LSBs, second in
  // 4 MSBs.
  //   byte 0: -8=0x8 (LSB), 7=0x7 (MSB) → 0x78
  //   byte 1: -1=0xF (LSB), 0=0x0 (MSB) → 0x0F
  //   byte 2:  3=0x3 (LSB), -4=0xC (MSB) → 0xC3
  static constexpr uint8_t kInt4RawBytes[] = {0x78, 0x0F, 0xC3};

  // INT4 test data with an ODD number of elements (5), to exercise the
  // ceil rounding of the length computation: ceil(5/2) = 3 bytes, where the
  // upper nibble of the last byte is unused padding.
  //   byte 0: -8=0x8 (LSB),  7=0x7 (MSB) → 0x78
  //   byte 1: -1=0xF (LSB),  0=0x0 (MSB) → 0x0F
  //   byte 2:  3=0x3 (LSB), pad=0x0 (MSB) → 0x03
  static constexpr int8_t kInt4OddTestValues[] = {-8, 7, -1, 0, 3};
  static constexpr size_t kInt4OddTestNumElements = 5;
  static constexpr uint8_t kInt4OddRawBytes[] = {0x78, 0x0F, 0x03};

  // Int32/Int8 test data for the null-check-only in-memory tests.
  static constexpr int32_t kInt32TestData[] = {10, 20, 30, 40};
  static constexpr int8_t kInt8TestData[] = {-128, -1, 0, 1, 127, 64};

  // Generic value verifier. |StorageT| is the type MLIR yields from
  // attr.getValues<StorageT>() (e.g. float, bool, int_4); |ExpectedT| is the
  // element type of the expected array (e.g. float, bool, int8_t).  The two
  // may differ, e.g. int4 is iterated as int_4 but compared widened to int8_t.
  template <typename StorageT, typename ExpectedT>
  static bool verifyTestData(const char *testName, mlir::ElementsAttr attr,
      llvm::ArrayRef<ExpectedT> expected) {
    if (!attr) {
      std::cerr << "[" << testName << "] attr is null\n";
      return false;
    }
    size_t i = 0;
    for (StorageT v : attr.getValues<StorageT>()) {
      if (i >= expected.size()) {
        std::cerr << "[" << testName << "] too many elements, expected "
                  << expected.size() << "\n";
        return false;
      }
      if (static_cast<ExpectedT>(v) != expected[i]) {
        std::cerr << "[" << testName << "] value[" << i << "] mismatch\n";
        return false;
      }
      ++i;
    }
    if (i != expected.size()) {
      std::cerr << "[" << testName << "] wrong element count: got " << i
                << ", expected " << expected.size() << "\n";
      return false;
    }
    return true;
  }

  // Verifier that only checks the attribute is non-null (used for the tests
  // that assert successful loading without checking element values).
  static bool verifyNonNull(const char *testName, mlir::ElementsAttr attr) {
    if (!attr) {
      std::cerr << "[" << testName << "] attr is null\n";
      return false;
    }
    return true;
  }

  // Builds an EXTERNAL TensorProto of type |dataType| with shape |dims| and a
  // single external_data entry set {location, offset, length}.  Used by both
  // the in-memory and on-file helpers below, which differ only in the values
  // they pass for |location| and |length|.
  static onnx::TensorProto makeExternalTensorProto(
      onnx::TensorProto::DataType dataType, std::initializer_list<int64_t> dims,
      llvm::StringRef location, uint64_t offset, llvm::StringRef length) {
    onnx::TensorProto tp;
    tp.set_name("test_tensor");
    tp.set_data_type(dataType);
    for (int64_t d : dims)
      tp.add_dims(d);
    tp.set_data_location(onnx::TensorProto::EXTERNAL);

    auto *locEntry = tp.add_external_data();
    locEntry->set_key("location");
    locEntry->set_value(location.str());

    auto *offEntry = tp.add_external_data();
    offEntry->set_key("offset");
    offEntry->set_value(std::to_string(offset));

    auto *lenEntry = tp.add_external_data();
    lenEntry->set_key("length");
    lenEntry->set_value(length.str());
    return tp;
  }

  using Verifier = std::function<bool(const char *, mlir::ElementsAttr)>;

  // In-memory external data test (location "*/_ORT_MEM_ADDR_/*").  The
  // "offset" carries the address of |rawBytes| and "length" its byte count.
  template <onnx::TensorProto::DataType OnnxDataType>
  bool testInMemoryExternalData(const char *testName, const void *rawBytes,
      size_t byteCount, std::initializer_list<int64_t> dims,
      const Verifier &verifier) {
    onnx::TensorProto tp =
        makeExternalTensorProto(OnnxDataType, dims, kInMemoryLocationTag,
            reinterpret_cast<uintptr_t>(rawBytes), std::to_string(byteCount));
    std::string errorMessage;
    auto attr = onnx_mlir::onnxTensorProtoToElmAttr(&ctx, "", tp, errorMessage);
    return attr && verifier(testName, *attr);
  }

  // "Exporter wrote length=0" zero-length fallback test.  Writes |byteCount|
  // bytes from |rawBytes| to a temp file, builds a TensorProto with length="0"
  // (exercising the recompute-from-shape fallback), loads and verifies.
  template <onnx::TensorProto::DataType OnnxDataType>
  bool testFileExternalDataWithZeroLength(const char *testName,
      const void *rawBytes, size_t byteCount,
      std::initializer_list<int64_t> dims, const Verifier &verifier) {
    llvm::SmallString<128> tmpPath;
    int fd = -1;
    if (llvm::sys::fs::createTemporaryFile(
            "onnx_ext_data_test", "bin", fd, tmpPath)) {
      std::cerr << "[" << testName << "] Could not create temp file\n";
      return false;
    }
    {
      llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
      os.write(static_cast<const char *>(rawBytes), byteCount);
    }

    // Pass only the filename; the directory is given as externalDataDir below.
    // Deliberately write "0" for length to exercise the fallback that
    // recomputes the byte count from the tensor shape and element type.
    onnx::TensorProto tp = makeExternalTensorProto(OnnxDataType, dims,
        llvm::sys::path::filename(tmpPath), /*offset=*/0, /*length=*/"0");

    const std::string tmpDir = llvm::sys::path::parent_path(tmpPath).str();
    std::string errorMessage;
    auto attr =
        onnx_mlir::onnxTensorProtoToElmAttr(&ctx, tmpDir, tp, errorMessage);

    llvm::sys::fs::remove(tmpPath);

    return attr && verifier(testName, *attr);
  }

  // Verifiers bound to the shared expected data.
  static bool verifyFloat(const char *n, mlir::ElementsAttr a) {
    return verifyTestData<float, float>(
        n, a, llvm::ArrayRef<float>(kFloatTestData, kFloatTestNumElements));
  }
  static bool verifyBool(const char *n, mlir::ElementsAttr a) {
    return verifyTestData<bool, bool>(
        n, a, llvm::ArrayRef<bool>(kBoolTestData, kBoolTestNumElements));
  }
  static bool verifyInt4(const char *n, mlir::ElementsAttr a) {
    return verifyTestData<int_4, int8_t>(
        n, a, llvm::ArrayRef<int8_t>(kInt4TestValues, kInt4TestNumElements));
  }
  static bool verifyInt4Odd(const char *n, mlir::ElementsAttr a) {
    return verifyTestData<int_4, int8_t>(n, a,
        llvm::ArrayRef<int8_t>(kInt4OddTestValues, kInt4OddTestNumElements));
  }

public:
  FrontendDialectHelperTest() { ctx.getOrLoadDialect<ONNXDialect>(); }

  bool testTensorProtoPayloadSize() {
    auto check = [](onnx::TensorProto::DataType dataType,
                     std::initializer_list<int64_t> dims, uint64_t expected) {
      onnx::TensorProto tensor;
      tensor.set_data_type(dataType);
      for (int64_t dim : dims)
        tensor.add_dims(dim);
      FailureOr<uint64_t> size = getONNXTensorPayloadSize(tensor);
      return succeeded(size) && *size == expected;
    };
    if (!check(onnx::TensorProto::FLOAT, {2, 3}, 24) ||
        !check(onnx::TensorProto::BOOL, {2, 3}, 6) ||
        !check(onnx::TensorProto::INT4, {5}, 3) ||
        !check(onnx::TensorProto::UINT2, {5}, 2) ||
        !check(onnx::TensorProto::FLOAT8E8M0, {5}, 5) ||
        !check(onnx::TensorProto::FLOAT6E2M3, {4}, 3) ||
        !check(onnx::TensorProto::FLOAT6E3M2, {5}, 4))
      return false;

    onnx::TensorProto unsupported;
    unsupported.set_data_type(onnx::TensorProto::STRING);
    unsupported.add_dims(1);
    if (succeeded(getONNXTensorPayloadSize(unsupported)))
      return false;

    onnx::TensorProto invalidShape;
    invalidShape.set_data_type(onnx::TensorProto::FLOAT);
    invalidShape.add_dims(-1);
    return failed(getONNXTensorPayloadSize(invalidShape));
  }

  // --- In-memory external data (location "*/_ORT_MEM_ADDR_/*") -------------

  bool testInMemoryExternalDataFloat32() {
    return testInMemoryExternalData<onnx::TensorProto::FLOAT>(
        "testInMemoryExternalDataFloat32", kFloatTestData,
        kFloatTestNumElements * sizeof(float), {2, 3}, verifyFloat);
  }

  // Per the ONNX spec, bools in raw_data / external_data are stored as 1 byte
  // per element (0x00 = false, 0x01 = true); they are NOT bit-packed.
  bool testInMemoryExternalDataBool() {
    return testInMemoryExternalData<onnx::TensorProto::BOOL>(
        "testInMemoryExternalDataBool", kBoolRawBytes,
        kBoolTestNumElements * sizeof(uint8_t), {2, 3}, verifyBool);
  }

  // ONNX packs 2 int4 values per byte (first element in 4 LSBs, second in
  // 4 MSBs), matching the raw_data packing described in the ONNX spec.
  bool testInMemoryExternalDataInt4() {
    return testInMemoryExternalData<onnx::TensorProto::INT4>(
        "testInMemoryExternalDataInt4", kInt4RawBytes, sizeof(kInt4RawBytes),
        {2, 3}, verifyInt4);
  }

  // Odd element count (5): the last byte's upper nibble is unused padding, so
  // ceil(5/2) = 3 bytes are stored.  Exercises the packed sub-byte rounding.
  bool testInMemoryExternalDataInt4Odd() {
    return testInMemoryExternalData<onnx::TensorProto::INT4>(
        "testInMemoryExternalDataInt4Odd", kInt4OddRawBytes,
        sizeof(kInt4OddRawBytes), {5}, verifyInt4Odd);
  }

  bool testInMemoryExternalDataInt32() {
    return testInMemoryExternalData<onnx::TensorProto::INT32>(
        "testInMemoryExternalDataInt32", kInt32TestData, sizeof(kInt32TestData),
        {2, 2}, verifyNonNull);
  }

  bool testInMemoryExternalDataInt8() {
    return testInMemoryExternalData<onnx::TensorProto::INT8>(
        "testInMemoryExternalDataInt8", kInt8TestData, sizeof(kInt8TestData),
        {2, 3}, verifyNonNull);
  }

  bool testEmptyTensorWithInMemoryExternalData() {
    // Empty tensor: 0 dims, null address, 0 length. Should load gracefully.
    return testInMemoryExternalData<onnx::TensorProto::FLOAT>(
        "testEmptyTensorWithInMemoryExternalData", /*rawBytes=*/nullptr,
        /*byteCount=*/0, {0}, verifyNonNull);
  }

  // --- On-file external data with "length=0" fallback ---------------------

  bool testFileExternalDataWithZeroLengthFloat32() {
    return testFileExternalDataWithZeroLength<onnx::TensorProto::FLOAT>(
        "testFileExternalDataWithZeroLengthFloat32", kFloatTestData,
        kFloatTestNumElements * sizeof(float), {2, 3}, verifyFloat);
  }

  // ONNX stores bools as 1 byte per element (not bit-packed), so the fallback
  // must use 8 bits per element, not i1 = 1 bit.
  bool testFileExternalDataWithZeroLengthBool() {
    return testFileExternalDataWithZeroLength<onnx::TensorProto::BOOL>(
        "testFileExternalDataWithZeroLengthBool", kBoolRawBytes,
        kBoolTestNumElements * sizeof(uint8_t), {2, 3}, verifyBool);
  }

  // The fallback computes ceil(N*4/8) = 3 bytes for 6 elements, matching the
  // packed representation.
  bool testFileExternalDataWithZeroLengthInt4() {
    return testFileExternalDataWithZeroLength<onnx::TensorProto::INT4>(
        "testFileExternalDataWithZeroLengthInt4", kInt4RawBytes,
        sizeof(kInt4RawBytes), {2, 3}, verifyInt4);
  }

  // Odd element count (5): the fallback must round up ceil(5/2) = 3 bytes
  // rather than truncating to 2, which is exactly what the length-inference
  // rounding needs to get right.
  bool testFileExternalDataWithZeroLengthInt4Odd() {
    return testFileExternalDataWithZeroLength<onnx::TensorProto::INT4>(
        "testFileExternalDataWithZeroLengthInt4Odd", kInt4OddRawBytes,
        sizeof(kInt4OddRawBytes), {5}, verifyInt4Odd);
  }

  bool testConcurrentExternalDataFileAccess() {
    llvm::SmallString<128> tmpPath;
    int fd = -1;
    if (llvm::sys::fs::createTemporaryFile(
            "onnx_ext_data_concurrent", "bin", fd, tmpPath))
      return false;
    {
      llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
      os.write(reinterpret_cast<const char *>(kFloatTestData),
          sizeof(kFloatTestData));
    }

    constexpr size_t threadCount = 8;
    std::atomic<size_t> ready{0};
    std::atomic<size_t> loaded{0};
    std::vector<uint8_t> succeeded(threadCount, false);
    std::vector<const llvm::MemoryBuffer *> buffers(threadCount, nullptr);
    std::vector<std::thread> threads;
    threads.reserve(threadCount);
    for (size_t i = 0; i < threadCount; ++i) {
      threads.emplace_back([&, i]() {
        MLIRContext context;
        context.getOrLoadDialect<ONNXDialect>();
        auto type = RankedTensorType::get({2, 3}, Float32Type::get(&context));
        ++ready;
        while (ready.load() != threadCount)
          std::this_thread::yield();

        auto bufferOrError = getExternalDataFile(tmpPath);
        ElementsAttr attr;
        if (bufferOrError) {
          std::shared_ptr<const llvm::MemoryBuffer> buffer = *bufferOrError;
          buffers[i] = buffer.get();
          std::string errorMessage;
          auto decoded = externalTensorBytesToElmAttr(
              type, std::move(buffer), 0, sizeof(kFloatTestData), errorMessage);
          if (decoded)
            attr = *decoded;
          succeeded[i] =
              verifyFloat("testConcurrentExternalDataFileAccess", attr);
        }
        ++loaded;
        while (loaded.load() != threadCount)
          std::this_thread::yield();
      });
    }
    for (std::thread &thread : threads)
      thread.join();
    llvm::sys::fs::remove(tmpPath);

    if (!llvm::all_of(succeeded, [](uint8_t value) { return value; }))
      return false;
    return llvm::all_of(buffers,
        [&](const llvm::MemoryBuffer *buffer) { return buffer == buffers[0]; });
  }

  bool testExternalDataFileReleasedWithContext() {
    llvm::SmallString<128> tmpPath;
    int fd = -1;
    if (llvm::sys::fs::createTemporaryFile(
            "onnx_ext_data_lifetime", "bin", fd, tmpPath))
      return false;
    {
      llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
      os.write(reinterpret_cast<const char *>(kFloatTestData),
          sizeof(kFloatTestData));
    }

    std::weak_ptr<const llvm::MemoryBuffer> mapping;
    bool retainedByAttribute = false;
    {
      MLIRContext context;
      context.getOrLoadDialect<ONNXDialect>();
      auto type = RankedTensorType::get({2, 3}, Float32Type::get(&context));
      auto bufferOrError = getExternalDataFile(tmpPath);
      if (!bufferOrError) {
        llvm::sys::fs::remove(tmpPath);
        return false;
      }
      std::shared_ptr<const llvm::MemoryBuffer> buffer = *bufferOrError;
      mapping = buffer;
      std::string errorMessage;
      auto attr = externalTensorBytesToElmAttr(
          type, std::move(buffer), 0, sizeof(kFloatTestData), errorMessage);
      retainedByAttribute =
          !mapping.expired() && attr &&
          verifyFloat("testExternalDataFileReleasedWithContext", *attr);
    }
    llvm::sys::fs::remove(tmpPath);
    return retainedByAttribute && mapping.expired();
  }

  bool testSerializedXFECastImport() {
    onnx::ModelProto model;
    model.set_ir_version(onnx::Version::IR_VERSION);
    auto *onnxOpset = model.add_opset_import();
    onnxOpset->set_domain("");
    onnxOpset->set_version(24);
    auto *xfeOpset = model.add_opset_import();
    xfeOpset->set_domain("com.amd.xfe");
    xfeOpset->set_version(1);

    onnx::GraphProto *graph = model.mutable_graph();
    graph->set_name("xfe_cast_import");
    onnx::ValueInfoProto *input = graph->add_input();
    input->set_name("x");
    auto *inputTensor = input->mutable_type()->mutable_tensor_type();
    inputTensor->set_elem_type(onnx::TensorProto::FLOAT);
    inputTensor->mutable_shape()->add_dim()->set_dim_value(2);

    onnx::NodeProto *cast = graph->add_node();
    cast->set_name("cast");
    cast->set_domain("com.amd.xfe");
    cast->set_op_type("Cast");
    cast->add_input("x");
    cast->add_output("y");
    auto *to = cast->add_attribute();
    to->set_name("to");
    to->set_type(onnx::AttributeProto::INT);
    to->set_i(onnx::TensorProto::BFLOAT16);
    auto addStringAttribute = [&](llvm::StringRef name, llvm::StringRef value) {
      auto *attribute = cast->add_attribute();
      attribute->set_name(name.str());
      attribute->set_type(onnx::AttributeProto::STRING);
      attribute->set_s(value.str());
    };
    addStringAttribute("round_mode", "toward_positive");
    addStringAttribute("saturation_mode", "finite");
    addStringAttribute("nan_mode", "propagate");

    onnx::NodeProto *identity = graph->add_node();
    identity->set_name("identity");
    identity->set_op_type("Identity");
    identity->add_input("y");
    identity->add_output("z");
    onnx::ValueInfoProto *output = graph->add_output();
    output->set_name("z");
    auto *outputTensor = output->mutable_type()->mutable_tensor_type();
    outputTensor->set_elem_type(onnx::TensorProto::BFLOAT16);
    outputTensor->mutable_shape()->add_dim()->set_dim_value(2);

    std::string encoded = model.SerializeAsString();
    OwningOpRef<ModuleOp> module;
    std::string error;
    ImportOptions options;
    options.runOnnxShapeInference = false;
    options.allowMissingOutputTypes = true;
    if (std::error_code ec = ImportFrontendModelArray(
            encoded.data(), encoded.size(), ctx, module, error, options)) {
      std::cerr << "[testSerializedXFECastImport] " << error << " ("
                << ec.message() << ")\n";
      return false;
    }

    XFECastOp importedCast;
    module->walk([&](XFECastOp op) { importedCast = op; });
    if (!importedCast || !importedCast.getTo().isBF16() ||
        importedCast.getRoundMode() != "toward_positive" ||
        importedCast.getSaturationMode() != "finite" ||
        importedCast.getNanMode() != "propagate" ||
        !isa<UnrankedTensorType>(importedCast.getOutput().getType()) ||
        failed(verify(*module))) {
      std::cerr
          << "[testSerializedXFECastImport] imported operation mismatch\n";
      return false;
    }
    return true;
  }

  // Test each TensorProto source against explicit encodings, including partial
  // final packing groups. FP6 is tested as an ElementsAttr because the ONNX
  // Constant schema does not admit FP6 tensors.
  template <typename T>
  bool testSmallTensorSources(ArrayRef<uint8_t> encodings,
      ArrayRef<uint8_t> rawBytes, ArrayRef<int32_t> protoEntries) {
    auto verifyEncoding = [&](const char *, ElementsAttr elements) {
      if (!elements)
        return false;
      auto dense = ElementsAttrBuilder::toDenseElementsAttr(elements);
      for (size_t i = 0; i < encodings.size(); ++i) {
        uint64_t actual;
        if constexpr (isSmallFPType<T>)
          actual = dense.getValues<llvm::APFloat>()[i]
                       .bitcastToAPInt()
                       .getZExtValue();
        else
          actual = dense.getValues<llvm::APInt>()[i].getZExtValue();
        if (actual != encodings[i])
          return false;
      }
      return true;
    };
    auto dtype = static_cast<onnx::TensorProto::DataType>(toBType<T>);
    onnx::TensorProto tensor;
    tensor.set_data_type(dtype);
    // Packing continues across rows; each row contains a single element.
    tensor.add_dims(encodings.size());
    tensor.add_dims(1);
    tensor.set_raw_data(rawBytes.data(), rawBytes.size());
    std::string errorMessage;
    auto raw = onnxTensorProtoToElmAttr(&ctx, "", tensor, errorMessage);
    if (!raw || !verifyEncoding("raw", *raw))
      return false;
    tensor.clear_raw_data();
    for (int32_t entry : protoEntries)
      tensor.add_int32_data(entry);
    auto typed = onnxTensorProtoToElmAttr(&ctx, "", tensor, errorMessage);
    if (!typed || !verifyEncoding("typed", *typed))
      return false;
    return testInMemoryExternalData<static_cast<onnx::TensorProto::DataType>(
               toBType<T>)>("memory", rawBytes.data(), rawBytes.size(),
               {static_cast<int64_t>(encodings.size()), 1}, verifyEncoding) &&
           testFileExternalDataWithZeroLength<
               static_cast<onnx::TensorProto::DataType>(toBType<T>)>("file",
               rawBytes.data(), rawBytes.size(),
               {static_cast<int64_t>(encodings.size()), 1}, verifyEncoding);
  }

  bool testSmallTensorSources() {
    // These byte sequences follow the protobuf's LSB-first examples.
    return testSmallTensorSources<float_6e2m3>({63}, {0x3f}, {63}) &&
           testSmallTensorSources<float_6e2m3>({0, 1}, {0x40, 0x00}, {0, 1}) &&
           testSmallTensorSources<float_6e3m2>(
               {0, 1, 2}, {0x40, 0x20, 0x00}, {0, 1, 2}) &&
           testSmallTensorSources<int_2>(
               {2, 3, 0, 1, 3}, {0x4e, 0x03}, {0x4e, 0x03}) &&
           testSmallTensorSources<uint_2>(
               {2, 3, 0, 1, 3}, {0x4e, 0x03}, {0x4e, 0x03}) &&
           testSmallTensorSources<float_4e2m1>(
               {0, 1, 2, 3, 15}, {0x10, 0x32, 0x0f}, {0x10, 0x32, 0x0f}) &&
           testSmallTensorSources<float_6e2m3>({0, 1, 2, 63, 32},
               {0x40, 0x20, 0xfc, 0x20}, {0, 1, 2, 63, 32}) &&
           testSmallTensorSources<float_6e3m2>({0, 1, 2, 63, 32},
               {0x40, 0x20, 0xfc, 0x20}, {0, 1, 2, 63, 32}) &&
           testSmallTensorSources<float_8e8m0>({0, 126, 127, 254, 255},
               {0, 126, 127, 254, 255}, {0, 126, 127, 254, 255});
  }

  bool runAllTests() {
    bool allPassed = true;

    allPassed = testSmallTensorSources() && allPassed;
    allPassed = testTensorProtoPayloadSize() && allPassed;
    allPassed = testInMemoryExternalDataFloat32() && allPassed;
    allPassed = testInMemoryExternalDataBool() && allPassed;
    allPassed = testInMemoryExternalDataInt4() && allPassed;
    allPassed = testInMemoryExternalDataInt4Odd() && allPassed;
    allPassed = testInMemoryExternalDataInt32() && allPassed;
    allPassed = testInMemoryExternalDataInt8() && allPassed;
    allPassed = testEmptyTensorWithInMemoryExternalData() && allPassed;
    allPassed = testFileExternalDataWithZeroLengthFloat32() && allPassed;
    allPassed = testFileExternalDataWithZeroLengthBool() && allPassed;
    allPassed = testFileExternalDataWithZeroLengthInt4() && allPassed;
    allPassed = testFileExternalDataWithZeroLengthInt4Odd() && allPassed;
    allPassed = testConcurrentExternalDataFileAccess() && allPassed;
    allPassed = testExternalDataFileReleasedWithContext() && allPassed;
    allPassed = testSerializedXFECastImport() && allPassed;

    return allPassed;
  }
};

int main(int /*argc*/, char * /*argv*/[]) {
  FrontendDialectHelperTest test;

  if (!test.runAllTests()) {
    return 1;
  }
  return 0;
}
