// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

/// This files defines the TensorName structure.
/// TensorName tracks the original name of a tensor along with a sequence of
/// transformations (reshape, transpose, pad, slice) that have been applied to
/// it.
/// Then TensorName API abstracts the underlying storage mechanism (attributes
/// on operations).

#include <cstdint>
#include <memory>
#include <string>

#include <llvm/Support/Casting.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>

#include <src/Dialect/ONNX/ONNXOps.hpp>
#include <src/Interface/TensorNameInference.hpp>

namespace onnx_mlir {

// Attribute -> Transform
std::unique_ptr<Transform> fromAttr(mlir::ArrayAttr arrayAttr);

// Op -> Transform (utilizing the OpInterface)
std::unique_ptr<Transform> fromOp(mlir::Operation *op);

/// Utility methods to be used by sub-classes or OpInterface implementations
mlir::SmallVector<int64_t> arrayToVector(mlir::ArrayAttr arrayAttr);
mlir::SmallVector<int64_t> denseToVector(mlir::DenseIntElementsAttr denseAttr);
mlir::SmallVector<int64_t> axesToVector(mlir::Value val, size_t rank);
mlir::ArrayAttr vecToAttr(
    mlir::MLIRContext *context, mlir::ArrayRef<int64_t> vector);

/// A typed integer cast. Its inverse is valid only on the forward image;
/// representability does not establish complete original-tensor identity.
class IntegerCastTransform : public Transform {
public:
  IntegerCastTransform(
      mlir::ArrayRef<int64_t> shape, mlir::Type fromType, mlir::Type toType);
  explicit IntegerCastTransform(mlir::ArrayAttr attr);
  /// Infer only a static same-shaped cast that preserves every source value.
  static std::unique_ptr<IntegerCastTransform> infer(
      mlir::Type inputType, mlir::Type outputType);
  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;
  [[nodiscard]] std::unique_ptr<Transform> invert() const override;
  [[nodiscard]] std::pair<mlir::Type, mlir::Type>
  getElementTypeTransition() const override {
    return {getFromDType(), getToDType()};
  }
  [[nodiscard]] mlir::Type getFromDType() const { return fromType; }
  [[nodiscard]] mlir::Type getToDType() const { return toType; }
  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::IntegerCast;
  }

private:
  mlir::Type fromType;
  mlir::Type toType;
};

/// A reshape preserves flat element order. It is an identity when the two
/// shapes match.
class ReshapeTransform : public Transform {
public:
  ReshapeTransform(
      mlir::ArrayRef<int64_t> inShape, mlir::ArrayRef<int64_t> outShape);

  ReshapeTransform(mlir::ArrayAttr attr);
  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;

  [[nodiscard]] bool isValidStaticMapping() const override;
  [[nodiscard]] bool isIdentity() const override;

  [[nodiscard]] std::unique_ptr<Transform> invert() const override;

  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::Reshape;
  }
};

/// A transpose maps each output axis to one input axis. With equal shapes,
/// it is an identity if it preserves the order of all non-unit axes.
class TransposeTransform : public Transform {
public:
  TransposeTransform(mlir::ArrayRef<int64_t> inShape,
      mlir::ArrayRef<int64_t> perm, mlir::ArrayRef<int64_t> outShape);

  TransposeTransform(mlir::ArrayAttr attr);
  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;

  [[nodiscard]] bool isValidStaticMapping() const override;
  [[nodiscard]] bool isIdentity() const override;

  [[nodiscard]] std::unique_ptr<Transform> invert() const override;

  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::Transpose;
  }

  /// Compose two validated permutations with matching intermediate shapes.
  TransposeTransform compose(const TransposeTransform &next) const;

  /// Whether the permutation leaves the flat element order unchanged.
  [[nodiscard]] bool preservesElementOrder() const;

  [[nodiscard]] mlir::ArrayRef<int64_t> getPerm() const { return perm; }

private:
  mlir::SmallVector<int64_t> perm;
};

/// Padding changes the extent of the selected axes. It is an identity if
/// every start and end adjustment is zero.
class PadTransform : public Transform {
public:
  PadTransform(mlir::ArrayRef<int64_t> inShape, mlir::ArrayRef<int64_t> starts,
      mlir::ArrayRef<int64_t> ends, mlir::ArrayRef<int64_t> axes,
      mlir::Attribute constant, mlir::ArrayRef<int64_t> outShape);

  PadTransform(mlir::ArrayAttr attr);
  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;

  [[nodiscard]] bool isValidStaticMapping() const override;
  [[nodiscard]] bool isIdentity() const override;

  [[nodiscard]] std::unique_ptr<Transform> invert() const override;

  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::Pad;
  }

  [[nodiscard]] mlir::ArrayRef<int64_t> getStarts() const { return starts; }
  [[nodiscard]] mlir::ArrayRef<int64_t> getEnds() const { return ends; }
  [[nodiscard]] mlir::ArrayRef<int64_t> getAxes() const { return axes; }

private:
  mlir::SmallVector<int64_t> starts;
  mlir::SmallVector<int64_t> ends;
  mlir::SmallVector<int64_t> axes;
  mlir::Attribute constant;
};

/// A recorded slice has unit steps and ONNX bound clipping. It is an
/// identity if the clipped bounds select every element on each axis.
class SliceTransform : public Transform {
public:
  SliceTransform(mlir::ArrayRef<int64_t> inShape,
      mlir::ArrayRef<int64_t> starts, mlir::ArrayRef<int64_t> ends,
      mlir::ArrayRef<int64_t> axes, mlir::ArrayRef<int64_t> outShape);

  SliceTransform(mlir::ArrayAttr attr);
  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;

  [[nodiscard]] bool isValidStaticMapping() const override;
  [[nodiscard]] bool isIdentity() const override;

  [[nodiscard]] std::unique_ptr<Transform> invert() const override;

  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::Slice;
  }

  [[nodiscard]] mlir::ArrayRef<int64_t> getStarts() const { return starts; }
  [[nodiscard]] mlir::ArrayRef<int64_t> getEnds() const { return ends; }
  [[nodiscard]] mlir::ArrayRef<int64_t> getAxes() const { return axes; }

private:
  mlir::SmallVector<int64_t> starts;
  mlir::SmallVector<int64_t> ends;
  mlir::SmallVector<int64_t> axes;
};

/// Tiling repeats each axis by its recorded multiple. It is an identity
/// if every multiple is one.
class TileTransform : public Transform {
public:
  TileTransform(mlir::ArrayRef<int64_t> inShape,
      mlir::ArrayRef<int64_t> multiples, mlir::ArrayRef<int64_t> outShape);

  TileTransform(mlir::ArrayAttr attr);
  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;

  [[nodiscard]] bool isValidStaticMapping() const override;
  [[nodiscard]] bool isIdentity() const override;

  [[nodiscard]] std::unique_ptr<Transform> invert() const override;

  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::Tile;
  }

  [[nodiscard]] mlir::ArrayRef<int64_t> getMultiples() const {
    return multiples;
  }

private:
  mlir::SmallVector<int64_t> multiples;
};

template <Transform::Kind QDQType>
class QDQTransform : public Transform {
public:
  QDQTransform(mlir::ArrayRef<int64_t> shape, double scale, int64_t zeroPoint,
      mlir::Type scaleType, mlir::Type zpType, mlir::Type expressedType = {});

  QDQTransform(mlir::ArrayAttr attr);
  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;

  [[nodiscard]] std::unique_ptr<Transform> invert() const override;

  static bool classof(const Transform *transform) {
    return transform->getKind() == QDQType;
  }

  [[nodiscard]] float getScale() const { return scale; }
  [[nodiscard]] int64_t getZeroPoint() const { return zeroPoint; }
  [[nodiscard]] mlir::Type getScaleType() const { return scaleType; }
  [[nodiscard]] mlir::Type getZpType() const { return zpType; }
  [[nodiscard]] mlir::Type getExpressedType() const { return expressedType; }

  [[nodiscard]] std::pair<mlir::Type, mlir::Type>
  getElementTypeTransition() const override {
    return {getFromDType(), getToDType()};
  }
  [[nodiscard]] mlir::Type getFromDType() const;
  [[nodiscard]] mlir::Type getToDType() const;

private:
  double scale;
  int64_t zeroPoint;
  mlir::Type scaleType;
  mlir::Type zpType;
  mlir::Type expressedType;
};

// template class QDQTransform<Transform::Kind::Dequantize>;
// template class QDQTransform<Transform::Kind::Quantize>;

using DequantizeTransform = QDQTransform<Transform::Kind::Dequantize>;
using QuantizeTransform = QDQTransform<Transform::Kind::Quantize>;

/// A convenience transform to hold multiple transforms
class ListTransform : public Transform {
public:
  ListTransform(mlir::SmallVector<std::unique_ptr<Transform>> &&transforms);

  mlir::Attribute toAttr(mlir::MLIRContext *context) const override;

  [[nodiscard]] std::unique_ptr<Transform> invert() const override;

  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::List;
  }

private:
  friend class TensorName;
  friend class TensorNameEntry;
  mlir::SmallVector<std::unique_ptr<Transform>> transforms;
};

/// Legacy tensor-name marker that protects a producer name from replacement.
class MultiUseConflict : public Transform {
public:
  MultiUseConflict();

  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;

  [[nodiscard]] std::unique_ptr<Transform> invert() const override;

  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::MultiUseConflict;
  }
};

/// A TensorName represents the name of a tensor along with the sequence of
/// transformations that have been applied to it.
class TensorName {
public:
  TensorName(std::string name);

  /// Constructs TensorName from MLIR value by extracting information from
  /// the "ResultNames" attribute or the function argument attribute.
  /// Does NOT `infer` the transforms. Multiple alternatives have no scalar
  /// name.
  explicit TensorName(mlir::Value value);

  /// Read a unique encoded ResultNames alternative and its ordered transforms.
  /// Ambiguous, unknown and invalid entries have no scalar name.
  explicit TensorName(mlir::Attribute attr);

  /// Infer the TensorName based on transforms
  static TensorName infer(mlir::Value value);

  /// True if TensorName corresponds to a valid tensor in ONNX
  explicit operator bool() const { return !name.empty(); }

  /// Get original name of the tensor
  [[nodiscard]] mlir::StringRef getNameStr() const { return name; }

  /// List of transforms to be applied
  [[nodiscard]] mlir::SmallVector<Transform *> getTransforms() const {
    return llvm::map_to_vector(
        transforms, [](const std::unique_ptr<Transform> &uptr) -> Transform * {
          return uptr.get();
        });
  }

  /// Add new transform at the end of list of tranforms
  void push_back(std::unique_ptr<Transform> transform);

  /// Attribute conversion
  [[nodiscard]] mlir::Attribute toAttr(mlir::MLIRContext *context) const;

  /// Set the TensorName to value by setting attribute to defining op
  mlir::LogicalResult setTo(mlir::Value value) const;

  static TensorName inferWithUse(mlir::Value value);
  static TensorName inferWithDef(mlir::Value value);

private:
  friend class TensorNameEntry;

  /// The original name of this tensor (e.g. the edge name in the ONNX model).
  std::string name;

  /// The list of transformations that need to be applied on top of the
  /// original tensor.
  mlir::SmallVector<std::unique_ptr<Transform>> transforms;
};

/// One entry in the result-indexed ResultNames array. An entry may be a name
/// ("A"), a name with transforms (["A", transform, ...]), or a list of
/// alternative records ([["A"], ["B", transform, ...]]). Nested lists flatten,
/// duplicates collapse and alternatives have a stable order. One result with
/// two plain names is written as ResultNames = [[["A"], ["B"]]].
///
/// State describes the entry's metadata. History validation separately checks
/// the transforms against a tensor type.
///
/// Inference can supply records for Absent or Unknown entries without recorded
/// names. A directly recorded empty string is a placeholder that inference may
/// replace with Known. Inference retains an explicit unknown peer when adding
/// valid records, so Unknown can carry known alternatives. Recorded entries
/// with names and malformed entries stop the inference walk.
///
/// Merging two entries requires proof that both describe the same value. It
/// accepts Known and Unknown, unions their alternatives, and preserves an
/// unknown peer. Appending a transform preserves the entry's state unless a
/// malformed record or a shape contradiction makes it Invalid.
///
/// The result writer accepts Known and Unknown entries. To clear an entry,
/// write an explicit Unknown.
class TensorNameEntry {
public:
  enum class State {
    Absent,     // Missing attribute or no stored entry for this result.
    NoOverride, // UnitAttr outside ResultNames.
    Known,      // One or more named records with no unknown peer.
    Unknown,    // A direct empty string or a reserved [""] record.
    Invalid,    // Malformed metadata or a definite history contradiction.
  };

  static TensorNameEntry parse(mlir::Attribute attr);
  /// Decode the same grammar/states without sorting or printing records.
  /// Preserve traversal order and duplicates for read-only diagnostics; this
  /// form is not a canonical identity for metadata publication or comparison.
  static TensorNameEntry parseForInspection(mlir::Attribute attr);
  static TensorNameEntry invalid();
  /// An unknown identity; independent exact value proofs may supply names.
  /// Serializes using the existing explicit array-empty-name representation.
  static TensorNameEntry explicitUnknown();
  /// True only for a directly parsed legacy empty StringAttr placeholder.
  bool isLegacyEmptyResult() const { return legacyEmptyResult; }
  State getState() const { return state; }
  /// Return owning handles so iteration/storage is safe on a temporary entry.
  /// The attribute payloads remain owned by their MLIRContext.
  mlir::SmallVector<mlir::ArrayAttr> getAlternatives() const {
    return alternatives;
  }
  bool hasUnknown() const { return unknown; }

  /// True for malformed metadata or multiple independently recorded aliases.
  /// Unknown alone does not block an independently proved name. The legacy
  /// allowEmptyResultName argument remains for source compatibility.
  bool blocksSingleNameFallback(bool allowEmptyResultName = false) const;

  /// Return the sole recorded name, even with an independent unknown peer.
  TensorName getUniqueName() const;

  /// Emit legacy singleton forms, or canonical nested full records. An invalid
  /// entry emits unknown; absent and unit remain distinct.
  mlir::Attribute toAttr(mlir::MLIRContext *context) const;

  /// Serialize a result entry, composing adjacent transposes in valid
  /// histories.
  mlir::Attribute toAttrForResult(mlir::Value result) const;

  /// Suffix plain known records; preserve transformed records and uncertainty.
  /// This renames metadata only; it does not establish value correspondence.
  TensorNameEntry withPlainNameSuffix(
      mlir::StringRef suffix, mlir::MLIRContext *context) const;

  /// Append one transform independently to every record, preserving unknown.
  /// Compose valid adjacent views and remove identity transformations.
  /// Reject definite endpoint contradictions; retain unresolved histories.
  /// This does not certify source completeness; do not carry names across
  /// arithmetic.
  TensorNameEntry appendTransform(
      const Transform &transform, mlir::MLIRContext *context) const;

private:
  friend TensorNameEntry mergeTensorNameEntries(const TensorNameEntry &first,
      const TensorNameEntry &second, mlir::Type endpointType);

  static TensorNameEntry parseImpl(mlir::Attribute attr, bool canonicalize);
  State state = State::Absent;
  bool unknown = false;
  // An empty string is an inference placeholder. Preserve [""] as an
  // unknown peer when inference supplies additional records.
  bool legacyEmptyResult = false;
  mlir::SmallVector<mlir::ArrayAttr> alternatives;
};

/// Produce a comparison key for one named history. The key retains the base
/// name and the recorded mapping to endpointType. A bare name uses the endpoint
/// as its source frame.
///
/// The normalizer removes identity steps and applies the supported composition
/// rules in TensorNameHistory.cpp. This is a normal form for those rules.
/// Equivalent mappings can have different keys. If the simplification does
/// not converge within the work limit, return the original record.
///
/// Return failure if validateTensorNameHistory cannot validate the record at a
/// static endpoint. This read-only query does not establish that the base
/// name belongs to the original model or that a caller can use it as a port
/// name.
mlir::FailureOr<mlir::ArrayAttr> normalizeTensorNameViewHistory(
    mlir::ArrayAttr record, mlir::Type endpointType);

/// The outcome of checking a single recorded history at an SSA value's type.
enum class TensorNameHistoryValidation {
  /// The record and its mapping are consistent at a static tensor endpoint.
  Valid,
  /// The input is malformed or is not a single history record.
  InvalidEncoding,
  /// The entry contains an explicit unknown name.
  Unknown,
  /// The mapping cannot be checked fully, for example with a dynamic shape
  /// or unranked endpoint or a conflict marker.
  Unsupported,
  /// A step has invalid controls, or an encoded element type conflicts with
  /// another step or with the endpoint.
  InvalidTransform,
  /// Consecutive steps disagree on the shape they share.
  Discontinuous,
  /// The final recorded shape disagrees with the actual endpoint shape.
  StaleEndpoint
};

/// Inspect one record's encoding, steps and endpoint without modifying IR.
/// Check for an identifiable contradiction even if part of the mapping is
/// unresolved. Model correspondence is checked separately.
TensorNameHistoryValidation validateTensorNameHistory(
    mlir::ArrayAttr record, mlir::Type endpointType);

/// Validate each recorded history without requiring its mapping to be fully
/// understood. Preserve unresolved histories and Unknown peers; return Invalid
/// for malformed controls, discontinuity or a contradictory typed endpoint.
/// This does not establish value correspondence or plain-name eligibility.
TensorNameEntry validateRecordedTensorNameEntry(
    const TensorNameEntry &entry, mlir::Type endpointType);

/// Read direct indexed metadata only; no inference, capture traversal or
/// writes. Present malformed outer metadata is invalid; a missing array tail is
/// absent.
TensorNameEntry getTensorNames(mlir::Value value);

/// Read direct indexed metadata using parseForInspection: no inference,
/// canonical sorting, printing or writes. Result unit remains invalid.
TensorNameEntry getTensorNamesForInspection(mlir::Value value);

/// Union saved known/unknown entries at one actual typed endpoint, preserving
/// unresolved histories and independent Unknown peers. Absent, unit and invalid
/// are rejected. Both must already describe the same SSA value by a
/// caller-proved contract; this only validates recorded controls,
/// shape/encoded-dtype continuity and final endpoint. An unencoded original
/// source dtype is not inferred. It does not infer source ownership, require
/// invertible views, or make a transformed base name eligible as a plain port
/// name. Return Invalid without writes for malformed or contradictory
/// histories. Conflict markers remain unresolved; retaining them does not prove
/// their base name eligible.
TensorNameEntry mergeTensorNameEntries(const TensorNameEntry &first,
    const TensorNameEntry &second, mlir::Type endpointType);

/// Replace one indexed result entry, preserving its peers. Absent, unit and
/// invalid entries are not assignments; pass an explicit unknown to clear.
mlir::LogicalResult setTensorNames(
    mlir::Value value, const TensorNameEntry &entry);

/// Infer all records using the existing defining-view or single-use policy.
/// These may cache complete transform records, but do not certify original
/// model ownership or completeness of an active model-value view.
TensorNameEntry inferTensorNamesWithDef(mlir::Value value);
TensorNameEntry inferTensorNamesWithUse(mlir::Value value);
TensorNameEntry inferTensorNames(mlir::Value value);

/// Read recorded producer identity through supported forward metadata maps.
/// Prefer indexed ResultNames or function-argument onnx.name. Entries without
/// known records may follow defining views, including Unknown. Malformed
/// metadata remains authoritative. Recovered names retain a genuine unknown
/// peer. This query does not change IR or establish model ownership or
/// plain-port-name eligibility.
TensorNameEntry getRecordedTensorNames(mlir::Value value);

class ReshapeOpTensorNameInference
    : public mlir::TensorNameInference::ExternalModel<
          ReshapeOpTensorNameInference, mlir::ONNXReshapeOp> {
public:
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransform(
      mlir::Operation *op) const;
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransformFromMetadata(
      mlir::Operation *op) const;
};

class TransposeOpTensorNameInference
    : public mlir::TensorNameInference::ExternalModel<
          TransposeOpTensorNameInference, mlir::ONNXTransposeOp> {
public:
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransform(
      mlir::Operation *op) const;
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransformFromMetadata(
      mlir::Operation *op) const;
};

class PadOpTensorNameInference
    : public mlir::TensorNameInference::ExternalModel<PadOpTensorNameInference,
          mlir::ONNXPadOp> {
public:
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransform(
      mlir::Operation *op) const;
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransformFromMetadata(
      mlir::Operation *op) const;
};

class SliceOpTensorNameInference
    : public mlir::TensorNameInference::ExternalModel<
          SliceOpTensorNameInference, mlir::ONNXSliceOp> {
public:
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransform(
      mlir::Operation *op) const;
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransformFromMetadata(
      mlir::Operation *op) const;
};

class TileOpTensorNameInference
    : public mlir::TensorNameInference::ExternalModel<TileOpTensorNameInference,
          mlir::ONNXTileOp> {
public:
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransform(
      mlir::Operation *op) const;
  std::unique_ptr<onnx_mlir::Transform> inferTensorNameTransformFromMetadata(
      mlir::Operation *op) const;
};

void registerTensorNameInferenceExternalModels(mlir::DialectRegistry &registry);

} // namespace onnx_mlir
