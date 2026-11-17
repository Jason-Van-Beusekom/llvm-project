//===-- PrepareAffineRaising.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Prepare FIR for raising to the affine dialect by MLIR's raise-scf-to-affine
// and affine-raise-from-memref passes. These MLIR passes run in a context where
// the FIR dialect is not loaded, so they see fir.convert as an opaque op and
// cannot follow Fortran index arithmetic across it. This pass rewrites
// fir.convert between standard integer/index types into the equivalent arith
// cast, and drops debug-only fir.declare_value ops that otherwise break the
// perfect loop nests affine tiling requires.
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

namespace fir {
#define GEN_PASS_DEF_PREPAREAFFINERAISING
#include "flang/Optimizer/Transforms/Passes.h.inc"
} // namespace fir

namespace {
class PrepareAffineRaising
    : public fir::impl::PrepareAffineRaisingBase<PrepareAffineRaising> {
public:
  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();

    llvm::SmallVector<fir::ConvertOp> converts;
    llvm::SmallVector<fir::DeclareValueOp> declareValues;
    func.walk([&](mlir::Operation *op) {
      if (auto conv = llvm::dyn_cast<fir::ConvertOp>(op))
        converts.push_back(conv);
      else if (auto decl = llvm::dyn_cast<fir::DeclareValueOp>(op))
        declareValues.push_back(decl);
    });

    auto isIntOrIndex = [](mlir::Type t) {
      return mlir::isa<mlir::IntegerType, mlir::IndexType>(t);
    };

    for (fir::ConvertOp conv : converts) {
      mlir::Value src = conv.getValue();
      mlir::Type srcTy = src.getType();
      mlir::Type dstTy = conv.getResult().getType();
      if (!isIntOrIndex(srcTy) || !isIntOrIndex(dstTy))
        continue;

      mlir::OpBuilder builder(conv);
      mlir::Location loc = conv.getLoc();
      mlir::Value repl;
      if (srcTy == dstTy) {
        repl = src;
      } else if (mlir::isa<mlir::IndexType>(srcTy) ||
                 mlir::isa<mlir::IndexType>(dstTy)) {
        repl = mlir::arith::IndexCastOp::create(builder, loc, dstTy, src);
      } else {
        // Fortran integers are signed, so a widening cast sign-extends.
        unsigned srcWidth = mlir::cast<mlir::IntegerType>(srcTy).getWidth();
        unsigned dstWidth = mlir::cast<mlir::IntegerType>(dstTy).getWidth();
        repl = dstWidth > srcWidth
                   ? mlir::Value(mlir::arith::ExtSIOp::create(builder, loc,
                                                              dstTy, src))
                   : mlir::Value(mlir::arith::TruncIOp::create(builder, loc,
                                                               dstTy, src));
      }
      conv.getResult().replaceAllUsesWith(repl);
      conv.erase();
    }

    // fir.declare_value only carries a debug effect; between loops it breaks the
    // perfect nests affine tiling needs. It has no results, so erasing is safe.
    for (fir::DeclareValueOp decl : declareValues)
      decl.erase();
  }
};
} // namespace
