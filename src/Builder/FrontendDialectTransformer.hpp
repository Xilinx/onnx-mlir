/*
 * SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
 */

//===--------- FrontendDialectTransformer.hpp - MLIR Operations -----------===//
//
// Copyright 2019-2024 The IBM Research Authors.
//
// =============================================================================
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_FRONTEND_TRANSFORMER_H
#define ONNX_MLIR_FRONTEND_TRANSFORMER_H

#include "llvm/ADT/ArrayRef.h"
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "onnx/onnx_pb.h"

#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

#include "src/Builder/FrontendDialectHelper.hpp"
#include "src/Support/ErrorHandling.hpp"

namespace mlir {
class MLIRContext;
template <typename OpTy>
class OwningOpRef;
class ModuleOp;
class Operation;
class PatternRewriter;
} // namespace mlir

//===----------------------------------------------------------------------===//
// Import a model into the ONNX-MLIR dialect.
//===----------------------------------------------------------------------===//

namespace onnx_mlir {

// callerOwnedData is a non-owning reference to the raw tensor payload at the
// address encoded by _ORT_MEM_ADDR_. The caller keeps it valid and bytewise
// immutable until the MLIRContext passed to ImportFrontendModel* is destroyed.
// backupModelPath names an on-disk model with the same immutable tensor
// snapshot. Assembly and bytecode record that path instead of callerOwnedData,
// allowing reloaded IR to materialize the tensor after caller-owned data is
// unavailable.
// See docs/InitializerSources.md for the complete source contract.
struct ExternalInitializerSource {
  llvm::ArrayRef<char> callerOwnedData;
  std::string backupModelPath;
};

struct InitializerIdentity {
  std::vector<std::string> scope;
  std::string name;

  bool operator<(const InitializerIdentity &other) const {
    return std::tie(scope, name) < std::tie(other.scope, other.name);
  }
  bool operator==(const InitializerIdentity &other) const {
    return scope == other.scope && name == other.name;
  }
};

/*!
 * Options to control the translation of an ONNX model to ONNX-MLIR.
 */
struct ImportOptions {
  bool verboseOutput = false;
  // Use types/shapes in the input-model for translation (for intermediate
  // variables)
  bool useOnnxModelTypes = true;
  bool runOnnxShapeInference = true;
  bool useOnnxModelTypesForCustomOps = true;
  bool invokeOnnxVersionConverter = false;
  bool allowSorting = true;
  bool useOutputNameAsLocation = false;
  bool addResultNamesAttr = false;

  // If true, type inference will be used to
  // infer missing output types. This is done by copying the, potential
  // inferred, output type of the node connected to the output. According to
  // ONNX, all outputs MUST have types. Therefore this option has to be
  // considered as a stretch best effort.
  bool allowMissingOutputTypes = false;

  // Custom shape information for the graph inputs.
  // Its format is 'input_id:dim,dim,dim|input_id:dim,dim,dim'
  // E.g. An ONNX model has two dynamic inputs
  //   - (arg0: tensor<?x?x?xf32>, arg1: tensor<?x5xf32>)
  // If we want to compile the model for static dimensions, we can use:
  //   - shapeInformation = '0:3,4,5|1:10,5'
  // to obtain a model with two staic inputs:
  //   - (arg0: tensor<3x4x5xf32>, arg1: tensor<10x5xf32>)
  //
  std::string shapeInformation = "";
  // Custom onnx.dim_params attributes for the graph inputs for specifying
  // relationship among their dynamic dimensions.
  // Its format is 'input_id:dim_id=sym,dim_id=sym,...|input_id:
  // dim_id=sym,dim_id=sym,...|input_id...'
  // E.g. An ONNX model has two dynamic inputs
  //   - (arg0: tensor<?x5xf32>, arg1: tensor<?x5xf32>)
  // If we want to specify that the first unknown dimension of arg0 and the
  // first unknown dimension of arg1 are the same, we can assign the two
  // dimensions to the same symbol "batch" as follows.
  //   - dimParams = '0:0=batch|1:0=batch'
  //
  std::string dimParams = "";
  // Directory to look for external data if any tensor has external
  // data location. If empty then external data is disabled.
  std::string externalDataDir = "";

  std::vector<std::string> functionsToDecompose = {};

  // Experimental initializer-source support, disabled by default. When false,
  // initializers are decoded eagerly and no source-model path, backup entries,
  // or extended caller-storage lifetime is required. When true, source
  // requirements apply even if all sources are materialized before return.
  bool useInitializerSources = false;
  // Structural operands and forced names take precedence over both skip
  // options.
  bool skipAllInitializerMaterialization = false;
  // Outermost names are unchanged. Nested names use MLIR symbol references,
  // for example @graph::@nested::@name.
  std::vector<std::string> skipInitializerMaterialization;
  // Scoped initializer names to materialize even when skip-all or skip-names
  // would otherwise leave them deferred.
  std::vector<std::string> forceInitializerMaterialization;

  // Required for every TensorProto::EXTERNAL initializer whose location is
  // "*/_ORT_MEM_ADDR_/*" when useInitializerSources is enabled. The key is
  // the initializer's structured graph scope and ONNX tensor name. The
  // value supplies caller-owned raw tensor data beginning at the address
  // encoded in the TensorProto and a durable backup-model path containing
  // the same scoped tensor. ONNX-MLIR keeps a non-owning reference to the data;
  // the lifetime requirement below applies. Relative backup paths are resolved
  // against externalDataDir. Import fails if an in-memory initializer has no
  // matching complete entry.
  std::map<InitializerIdentity, ExternalInitializerSource>
      externalInitializerBackups;

  // Durable ONNX model containing the same immutable initializer snapshot as
  // the imported model, including initializer values, types, shapes, and scoped
  // names. Import does not read payloads to check that the snapshots agree.
  // File import supplies its absolute input path automatically. Array and
  // ModelProto callers must provide this path for embedded sources when
  // useInitializerSources is enabled, even if all sources are materialized
  // before return. Explicit relative paths are resolved against
  // externalDataDir.
  std::string initializerSourceModelPath;
};

// Lifetime contract for ImportFrontendModel* source references:
//
// ImportOptions and ordinary input buffers are referenced only for the duration
// of an import call. When useInitializerSources is false, the input ModelProto
// and initializer data are also needed only for the duration of the call.
// When useInitializerSources is true, storage referenced by a process-local
// initializer source must remain alive and bytewise immutable until the
// MLIRContext passed to the import call is destroyed, even if all sources are
// materialized before return. Cloning the returned IR copies the non-owning
// reference and does not extend the storage lifetime.
//
// When useInitializerSources is enabled, ModelProto entry points store
// non-owning references to selected embedded TensorProto initializers. The
// caller must therefore keep that ModelProto alive and immutable for the
// context lifetime. File and array entry points parse temporary ModelProto
// objects and create disk-only sources instead.
// ExternalInitializerSource supplies the corresponding caller-owned byte view
// for an _ORT_MEM_ADDR_ initializer.

/*!
 *  Load an ONNX model proto from a file into a protobuf object.
 *  @param model_fname file name pointing to the onnx model protobuf.
 *  @param errorMessage error message.
 *  @param model Out parameter: the onnx model protobuf.
 */
[[nodiscard]] std::error_code LoadModelProtoFromFile(
    llvm::StringRef model_fname, std::string &errorMessage,
    onnx::ModelProto &model);

/*!
 *  Import an ONNX model array into the ONNX Dialect.
 *  @param onnxBuffer buffer containing onnx model protobuf.
 *  @param bufferSize size of buffer containing onnx model protobuf.
 *  @param MLIR::module generated for the ONNX model.
 *  @pre Process-local source storage in options obeys the lifetime contract
 *  above.
 */
[[nodiscard]] std::error_code ImportFrontendModelArray(const void *onnxBuffer,
    int bufferSize, mlir::MLIRContext &context,
    mlir::OwningOpRef<mlir::ModuleOp> &module, std::string &errorMessage,
    const ImportOptions &options = ImportOptions());

/*!
 *  Import an ONNX model file into the ONNX Dialect.
 *  @param model_fname file name pointing to the onnx model protobuf.
 *  @param MLIR::module generated for the ONNX model.
 *  @pre Process-local source storage in options obeys the lifetime contract
 *  above.
 */
[[nodiscard]] std::error_code ImportFrontendModelFile(
    llvm::StringRef model_fname, mlir::MLIRContext &context,
    mlir::OwningOpRef<mlir::ModuleOp> &module, std::string &errorMessage,
    const ImportOptions &options = ImportOptions());

/*!
 *  Import an ONNX model proto with pre-processing into the ONNX Dialect.
 *  The pre-processing depends on @param options and can involve topologically
 *  sorting, shape inference and opset conversion.
 *  @param model the onnx model protobuf.
 *  @param MLIR::module generated for the ONNX model.
 *  @pre Process-local source storage in model or options obeys the lifetime
 *  contract above whenever a source references caller-owned storage.
 */
[[nodiscard]] std::error_code ImportFrontendModelWithPreProcessing(
    onnx::ModelProto &model, mlir::MLIRContext &context,
    mlir::OwningOpRef<mlir::ModuleOp> &module, const ImportOptions &options,
    std::string &errorMessage);

/*!
 *  Import an ONNX model proto into the ONNX Dialect.
 *  @param model the onnx model protobuf.
 *  @param MLIR::module generated for the ONNX model.
 *  @pre Process-local source storage in model or options obeys the lifetime
 *  contract above whenever a source references caller-owned storage.
 */
[[nodiscard]] std::error_code ImportFrontendModel(const onnx::ModelProto &model,
    mlir::MLIRContext &context, mlir::OwningOpRef<mlir::ModuleOp> &module,
    std::string &errorMessage, const ImportOptions &options = ImportOptions());

/*!
 *  TODO: Import models into other extension dialects that cover the
 *  operations specific to other frameworks such as Tensorflow or Pytorch.
 */

// Replace an ONNX tensor op with its schema function. Return failure without
// changing the IR if the function cannot be imported with the original result
// types. The node carries the function attributes, and the op supplies the SSA
// operands and result types.
mlir::LogicalResult expandONNXSchemaFunction(mlir::Operation *op,
    onnx::NodeProto node, int opset, mlir::PatternRewriter &rewriter);

} // namespace onnx_mlir
#endif
