// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

include "mlir/IR/OpBase.td"

def TensorNameInference : OpInterface<"TensorNameInference"> {
  let methods = [
    InterfaceMethod<"Return Transform representing the Op",
                    "std::unique_ptr<onnx_mlir::Transform>",
                    "inferTensorNameTransform">,
    InterfaceMethod<
        "Return an operand-zero to result-zero transform using only types and "
        "attributes; never read tensor contents. Return null when unsupported.",
        "std::unique_ptr<onnx_mlir::Transform>",
        "inferTensorNameTransformFromMetadata", (ins), "",
        /*defaultImplementation=*/[{ return nullptr; }]>
    ];
  let cppNamespace = "::mlir";
}
