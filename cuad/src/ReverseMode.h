// cuad — reverse (adjoint) mode source-to-source AD for CUDA.
//
// For y = f(x) this generates f_b that propagates adjoints backward:
//   x_b += (df/dx)^T * y_b
// Output adjoints (y_b) are seeds; input adjoints (x_b) accumulate. The body is
// a forward *primal* sweep (recomputing intermediates and PUSHing values that
// get overwritten) followed by a reversed *adjoint* sweep (POPing to restore
// primal state and distributing each result's adjoint onto its operands).
//
// v1 scope:
//   - void kernels AND value-returning __device__ functions (return adjoint is
//     seeded through a trailing parameter);
//   - straight-line math, reduction/counted for-loops (reversed via a tape),
//     guard if-statements with non-active conditions;
//   - = , += , -= , *= , /=  (overwrites handled by the tape);
//   - cross-call adjoints: a call to another differentiable function becomes a
//     call to its _b companion.
// Tape: a per-thread LIFO stack (cuad_push / cuad_pop, see test/cuad_tape.h).
// Still TODO: struct/member fields, atomics, non-canonical loop reversal
// (kept in forward order with a warning), and calls whose active arguments are
// not simple lvalues.

#pragma once
#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/Stmt.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Lex/Lexer.h"
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "Activity.h"

namespace cuad {
using namespace clang;

class ReverseMode {
  ASTContext &Ctx;
  const SourceManager &SM;
  const LangOptions &LO;
  PrintingPolicy PP;
  Activity Act;
  std::set<const VarDecl *> taped_;  // scalar locals overwritten -> push/pop
  std::set<const VarDecl *> reused_; // local arrays written by >1 call -> tape
  std::string curRetSeed_;           // return-adjoint seed param (value-ret fns)
  mutable int tmp_ = 0;              // fresh snapshot-variable counter

public:
  explicit ReverseMode(ASTContext &C)
      : Ctx(C), SM(C.getSourceManager()), LO(C.getLangOpts()),
        PP(C.getPrintingPolicy()) {
    PP.SuppressTagKeyword = true;
  }

  std::string genFunction(const FunctionDecl *FD) {
    Act = Activity();
    Act.run(FD);
    taped_.clear();
    reused_.clear();
    tmp_ = 0;
    collectTaped(FD->getBody());
    { // local arrays written as active output args by >1 differentiable call
      std::map<const VarDecl *, int> cnt;
      collectReused(FD->getBody(), cnt);
      for (auto &kv : cnt)
        if (kv.second >= 2)
          reused_.insert(kv.first);
    }

    std::string out;
    for (const auto *a : FD->specific_attrs<AnnotateAttr>()) {
      StringRef s = a->getAnnotation();
      if (s == "cuda_global")
        out += "__global__ ";
      else if (s == "cuda_device")
        out += "__device__ ";
      else if (s == "cuda_host")
        out += "__host__ ";
    }
    QualType ret = FD->getReturnType();
    curRetSeed_.clear();
    if (!ret->isVoidType()) {
      if (ret->isRealFloatingType())
        curRetSeed_ = FD->getNameAsString() + "_seed_b";
      else
        out += "// TODO(cuad): reverse of non-floating return type; emitting "
               "void adjoint.\n";
    }
    out += "void " + FD->getNameAsString() + "_b(";
    bool first = true;
    for (const ParmVarDecl *p : FD->parameters()) {
      if (!first)
        out += ", ";
      first = false;
      out += tstr(p->getType()) + " " + p->getNameAsString();
      if (isActiveType(p->getType()))
        out += ", " + adjParam(p);
    }
    if (!curRetSeed_.empty()) {
      if (!first)
        out += ", ";
      out += tstr(ret) + " " + curRetSeed_;
    }
    out += ")\n{\n";
    if (!taped_.empty() || !reused_.empty()) // per-thread private tape
      out += "  double _cuad_tape[CUAD_TAPE_SIZE]; int _cuad_tp = 0;\n";
    if (const auto *body = dyn_cast_or_null<CompoundStmt>(FD->getBody())) {
      std::vector<const Stmt *> stmts(body->body_begin(), body->body_end());
      out += genScope(stmts, 1);
    }
    out += "}\n";
    return out;
  }

private:
  // ---------------- helpers ----------------
  std::string tstr(QualType qt) const { return qt.getAsString(PP); }
  std::string src(SourceRange r) const {
    return Lexer::getSourceText(CharSourceRange::getTokenRange(r), SM, LO).str();
  }
  std::string prim(const Expr *e) const { return src(e->getSourceRange()); }
  static bool isFloat(const Expr *e) {
    return e->getType()->isRealFloatingType();
  }
  static std::string declName(const DeclRefExpr *d) {
    return d->getNameInfo().getName().getAsString();
  }
  static bool isActiveType(QualType qt) {
    qt = qt.getCanonicalType();
    if (qt->isPointerType())
      return qt->getPointeeType()->isRealFloatingType();
    if (qt->isArrayType())
      return qt->getAsArrayTypeUnsafe()->getElementType()->isRealFloatingType();
    return qt->isRealFloatingType();
  }
  std::string adjParam(const ParmVarDecl *p) const {
    QualType qt = p->getType().getCanonicalType();
    std::string nm = p->getNameAsString() + "_b";
    if (qt->isPointerType())
      return tstr(qt->getPointeeType().getUnqualifiedType()) + " *" + nm;
    return tstr(qt.getUnqualifiedType()) + " &" + nm;
  }
  static std::string mulT(const std::string &a, const std::string &b) {
    if (a == "0" || b == "0")
      return "0";
    if (a == "1")
      return b;
    if (b == "1")
      return a;
    return "(" + a + ")*(" + b + ")";
  }
  std::string arrayDims(QualType qt, QualType &elemOut) const {
    std::string d;
    qt = qt.getCanonicalType();
    while (const auto *cat = Ctx.getAsConstantArrayType(qt)) {
      d += "[" + std::to_string(cat->getSize().getZExtValue()) + "]";
      qt = cat->getElementType();
    }
    elemOut = qt;
    return d;
  }
  static bool isGuard(const Stmt *s) {
    const auto *is = dyn_cast<IfStmt>(s);
    return is && !is->getElse() && isa_and_nonnull<CompoundStmt>(is->getThen());
  }
  // A loop whose body declares active locals must recompute its primal inside
  // the backward loop (per-iteration), rather than reproduce it once outside.
  bool loopHasActiveLocals(const Stmt *s) const {
    if (!s)
      return false;
    if (const auto *ds = dyn_cast<DeclStmt>(s))
      for (const Decl *d : ds->decls())
        if (const auto *vd = dyn_cast<VarDecl>(d))
          if (Act.isVaried(vd) && isActiveType(vd->getType()))
            return true;
    for (const Stmt *c : s->children())
      if (loopHasActiveLocals(c))
        return true;
    return false;
  }
  static bool isUserDiffFn(const FunctionDecl *fd) {
    return fd && fd->hasBody() && fd->getDeclName().isIdentifier();
  }
  static bool isNamed(const FunctionDecl *fd, StringRef n) {
    return fd && fd->getDeclName().isIdentifier() && fd->getName() == n;
  }
  static const CallExpr *asCall(const Stmt *s) {
    if (const auto *ewc = dyn_cast<ExprWithCleanups>(s))
      s = ewc->getSubExpr();
    if (const auto *e = dyn_cast<Expr>(s))
      return dyn_cast<CallExpr>(e->IgnoreImpCasts());
    return nullptr;
  }

  // ---- tape set: local scalar-floating vars that are reassigned ----
  static const VarDecl *localScalarTarget(const Expr *lhs) {
    const Expr *e = lhs->IgnoreParenImpCasts();
    if (const auto *d = dyn_cast<DeclRefExpr>(e))
      if (const auto *vd = dyn_cast<VarDecl>(d->getDecl()))
        if (vd->isLocalVarDecl() && vd->getType()->isRealFloatingType())
          return vd;
    return nullptr;
  }
  void collectTaped(const Stmt *s) {
    if (!s)
      return;
    if (const auto *bo = dyn_cast<BinaryOperator>(s))
      if (bo->isAssignmentOp())
        if (const VarDecl *v = localScalarTarget(bo->getLHS()))
          if (Act.isVaried(v))
            taped_.insert(v);
    for (const Stmt *c : s->children())
      collectTaped(c);
  }
  const VarDecl *tapedAssignTarget(const Stmt *s) const {
    if (const auto *bo = dyn_cast<BinaryOperator>(s))
      if (bo->isAssignmentOp())
        if (const VarDecl *v = localScalarTarget(bo->getLHS()))
          if (taped_.count(v))
            return v;
    return nullptr;
  }

  // ---- reused output arrays (e.g. faceI(...,S,C) called for several faces) ----
  void collectReused(const Stmt *s, std::map<const VarDecl *, int> &cnt) const {
    if (!s)
      return;
    if (const auto *ce = dyn_cast<CallExpr>(s)) {
      const FunctionDecl *fd = ce->getDirectCallee();
      if (isUserDiffFn(fd))
        for (unsigned i = 0; i < ce->getNumArgs(); ++i) {
          const ParmVarDecl *p =
              i < fd->getNumParams() ? fd->getParamDecl(i) : nullptr;
          if (!p || !isActiveType(p->getType()))
            continue;
          const Expr *arg = ce->getArg(i)->IgnoreParenImpCasts();
          if (const auto *d = dyn_cast<DeclRefExpr>(arg))
            if (const auto *vd = dyn_cast<VarDecl>(d->getDecl()))
              if (vd->isLocalVarDecl() &&
                  Ctx.getAsConstantArrayType(vd->getType()))
                cnt[vd]++;
        }
    }
    for (const Stmt *c : s->children())
      collectReused(c, cnt);
  }
  // (array, element-count) pairs of a call's reused active output-array args
  std::vector<std::pair<const VarDecl *, uint64_t>>
  reusedOutArgs(const CallExpr *ce) const {
    std::vector<std::pair<const VarDecl *, uint64_t>> v;
    const FunctionDecl *fd = ce->getDirectCallee();
    if (!isUserDiffFn(fd))
      return v;
    for (unsigned i = 0; i < ce->getNumArgs(); ++i) {
      const ParmVarDecl *p =
          i < fd->getNumParams() ? fd->getParamDecl(i) : nullptr;
      if (!p || !isActiveType(p->getType()))
        continue;
      const Expr *arg = ce->getArg(i)->IgnoreParenImpCasts();
      if (const auto *d = dyn_cast<DeclRefExpr>(arg))
        if (const auto *vd = dyn_cast<VarDecl>(d->getDecl()))
          if (reused_.count(vd))
            if (const auto *cat = Ctx.getAsConstantArrayType(vd->getType()))
              v.push_back({vd, cat->getSize().getZExtValue()});
    }
    return v;
  }
  // save reused output arrays before an overwriting call (forward sweep)
  std::string tapePushCall(const CallExpr *ce, const std::string &ind) const {
    std::string out;
    for (auto &ae : reusedOutArgs(ce))
      for (uint64_t e = 0; e < ae.second; ++e)
        out += ind + "cuad_push(" + ae.first->getNameAsString() + "[" +
               std::to_string(e) + "]);\n";
    return out;
  }
  // restore them in reverse (LIFO) after the reversed call
  std::string tapePopCall(const CallExpr *ce, const std::string &ind) const {
    std::string out;
    auto v = reusedOutArgs(ce);
    for (auto it = v.rbegin(); it != v.rend(); ++it)
      for (uint64_t e = it->second; e-- > 0;)
        out += ind + "cuad_pop(" + it->first->getNameAsString() + "[" +
               std::to_string(e) + "]);\n";
    return out;
  }

  // adjoint storage location of an active lvalue (or "" if inactive)
  std::string adjLoc(const Expr *e) const {
    e = e->IgnoreParenImpCasts();
    if (const auto *dre = dyn_cast<DeclRefExpr>(e))
      return Act.isVaried(dre->getDecl()) ? declName(dre) + "_b" : "";
    if (const auto *ase = dyn_cast<ArraySubscriptExpr>(e)) {
      const Expr *b = ase->getBase()->IgnoreParenImpCasts();
      if (const auto *d = dyn_cast<DeclRefExpr>(b))
        return Act.isVaried(d->getDecl())
                   ? declName(d) + "_b[" + prim(ase->getIdx()) + "]"
                   : "";
    }
    if (const auto *uo = dyn_cast<UnaryOperator>(e))
      if (uo->getOpcode() == UO_Deref) {
        const Expr *s = uo->getSubExpr()->IgnoreParenImpCasts();
        if (const auto *d = dyn_cast<DeclRefExpr>(s))
          return Act.isVaried(d->getDecl()) ? "(*" + declName(d) + "_b)" : "";
      }
    if (const auto *me = dyn_cast<MemberExpr>(e)) {
      const Expr *base = me->getBase()->IgnoreParenImpCasts();
      if (const auto *d = dyn_cast<DeclRefExpr>(base))
        if (Act.isVaried(d->getDecl()))
          return declName(d) + (me->isArrow() ? "_b->" : "_b.") +
                 me->getMemberDecl()->getNameAsString();
    }
    return "";
  }

  // A shared adjoint (function-parameter storage) can be written by many
  // threads at once, so accumulate atomically; per-thread locals use plain +=.
  bool isSharedAdjoint(const Expr *e) const {
    e = e->IgnoreParenImpCasts();
    const ValueDecl *d = nullptr;
    if (const auto *dre = dyn_cast<DeclRefExpr>(e))
      d = dre->getDecl();
    else if (const auto *ase = dyn_cast<ArraySubscriptExpr>(e)) {
      if (const auto *b = dyn_cast<DeclRefExpr>(ase->getBase()->IgnoreParenImpCasts()))
        d = b->getDecl();
    } else if (const auto *uo = dyn_cast<UnaryOperator>(e)) {
      if (uo->getOpcode() == UO_Deref)
        if (const auto *b =
                dyn_cast<DeclRefExpr>(uo->getSubExpr()->IgnoreParenImpCasts()))
          d = b->getDecl();
    } else if (const auto *me = dyn_cast<MemberExpr>(e)) {
      if (const auto *b = dyn_cast<DeclRefExpr>(me->getBase()->IgnoreParenImpCasts()))
        d = b->getDecl();
    }
    return d && isa<ParmVarDecl>(d);
  }
  static std::string addrOf(const std::string &loc) {
    if (loc.size() >= 3 && loc[0] == '(' && loc[1] == '*') // "(*p_b)" -> "p_b"
      return loc.substr(2, loc.size() - 3);
    return "&" + loc;
  }
  // Emit one adjoint accumulation: atomic for shared storage, += for private.
  void emitAccum(const Expr *e, const std::string &loc, const std::string &seed,
                 std::string &out, const std::string &ind) const {
    if (loc.empty())
      return;
    if (isSharedAdjoint(e))
      out += ind + "atomicAdd(" + addrOf(loc) + ", " + seed + ");\n";
    else
      out += ind + loc + " += " + seed + ";\n";
  }

  // ---------------- adjoint of an expression ----------------
  void pushAdj(const Expr *e, const std::string &seed, std::string &out,
               const std::string &ind) const {
    if (seed == "0")
      return;
    if (const auto *c = dyn_cast<CastExpr>(e))
      return pushAdj(c->getSubExpr(), seed, out, ind);
    if (const auto *p = dyn_cast<ParenExpr>(e))
      return pushAdj(p->getSubExpr(), seed, out, ind);
    if (isa<FloatingLiteral>(e) || isa<IntegerLiteral>(e))
      return;
    if (!isFloat(e))
      return;
    if (isa<DeclRefExpr>(e) || isa<ArraySubscriptExpr>(e) || isa<MemberExpr>(e))
      return emitAccum(e, adjLoc(e), seed, out, ind);
    if (const auto *uo = dyn_cast<UnaryOperator>(e)) {
      switch (uo->getOpcode()) {
      case UO_Minus:
        return pushAdj(uo->getSubExpr(), "-(" + seed + ")", out, ind);
      case UO_Plus:
        return pushAdj(uo->getSubExpr(), seed, out, ind);
      case UO_Deref:
        return emitAccum(e, adjLoc(e), seed, out, ind);
      default:
        return;
      }
    }
    if (const auto *bo = dyn_cast<BinaryOperator>(e)) {
      const Expr *L = bo->getLHS(), *R = bo->getRHS();
      switch (bo->getOpcode()) {
      case BO_Add:
        pushAdj(L, seed, out, ind);
        pushAdj(R, seed, out, ind);
        return;
      case BO_Sub:
        pushAdj(L, seed, out, ind);
        pushAdj(R, "-(" + seed + ")", out, ind);
        return;
      case BO_Mul:
        pushAdj(L, mulT(seed, prim(R)), out, ind);
        pushAdj(R, mulT(prim(L), seed), out, ind);
        return;
      case BO_Div:
        pushAdj(L, "(" + seed + ")/(" + prim(R) + ")", out, ind);
        pushAdj(R,
                "-(" + mulT(seed, prim(L)) + ")/((" + prim(R) + ")*(" +
                    prim(R) + "))",
                out, ind);
        return;
      default:
        return;
      }
    }
    if (const auto *call = dyn_cast<CallExpr>(e))
      return pushAdjCall(call, seed, out, ind);
  }

  void pushAdjCall(const CallExpr *call, const std::string &seed,
                   std::string &out, const std::string &ind) const {
    const FunctionDecl *fd = call->getDirectCallee();
    std::string fn = fd ? fd->getNameAsString() : "";
    unsigned n = call->getNumArgs();
    static const char *kF[] = {"sinf", "cosf",  "tanf",  "expf",  "logf",
                               "sqrtf", "tanhf", "fabsf", "powf",  "fminf",
                               "fmaxf"};
    for (const char *g : kF)
      if (fn == g) {
        fn.pop_back();
        break;
      }
    if (n == 0)
      return;
    const Expr *a0 = call->getArg(0);
    std::string pa = prim(a0);
    if (n == 2 && fn == "pow") {
      const Expr *a1 = call->getArg(1);
      std::string pb = prim(a1);
      pushAdj(a0, mulT("(" + pb + ")*pow(" + pa + ",(" + pb + ")-1)", seed), out,
              ind);
      pushAdj(a1, mulT("pow(" + pa + "," + pb + ")*log(" + pa + ")", seed), out,
              ind);
      return;
    }
    if (n == 2 && (fn == "fmax" || fn == "max" || fn == "fmin" || fn == "min")) {
      const Expr *a1 = call->getArg(1);
      std::string cmp = (fn == "fmax" || fn == "max") ? " >= " : " <= ";
      std::string cnd = "(" + pa + ")" + cmp + "(" + prim(a1) + ")";
      pushAdj(a0, "(" + cnd + " ? (" + seed + ") : 0)", out, ind);
      pushAdj(a1, "(" + cnd + " ? 0 : (" + seed + "))", out, ind);
      return;
    }
    std::string m;
    if (fn == "sin")
      m = "cos(" + pa + ")";
    else if (fn == "cos")
      m = "-sin(" + pa + ")";
    else if (fn == "tan")
      m = "1.0/(cos(" + pa + ")*cos(" + pa + "))";
    else if (fn == "exp")
      m = "exp(" + pa + ")";
    else if (fn == "log")
      m = "1.0/(" + pa + ")";
    else if (fn == "sqrt")
      m = "1.0/(2*sqrt(" + pa + "))";
    else if (fn == "tanh")
      m = "(1 - tanh(" + pa + ")*tanh(" + pa + "))";
    else if (fn == "fabs" || fn == "abs")
      m = "((" + pa + ") >= 0 ? 1.0 : -1.0)";
    else {
      out += ind + "// TODO(cuad): adjoint of call '" + fn + "' unhandled\n";
      return;
    }
    pushAdj(a0, mulT(m, seed), out, ind);
  }

  // ---- cross-call: call the callee's _b companion ----
  // Active arguments that are simple lvalues pass their adjoint location
  // directly; computed active arguments get a temporary adjoint that is
  // distributed back into the argument expression after the call.
  std::string genReverseCall(const CallExpr *call, const std::string &retSeed,
                             const std::string &ind) const {
    const FunctionDecl *fd = call->getDirectCallee();
    std::string pre, args, postSeeds;
    std::vector<std::pair<const Expr *, std::string>> post;
    bool first = true;
    for (unsigned i = 0; i < call->getNumArgs(); ++i) {
      const Expr *arg = call->getArg(i);
      const ParmVarDecl *p =
          i < fd->getNumParams() ? fd->getParamDecl(i) : nullptr;
      if (!first)
        args += ", ";
      first = false;
      args += prim(arg);
      if (!p || !isActiveType(p->getType()))
        continue;
      std::string loc = adjLoc(arg);
      const Expr *ae = arg->IgnoreParenImpCasts();
      if (!loc.empty()) {
        args += ", " + loc;
      } else if (p->getType().getCanonicalType()->isPointerType()) {
        if (const auto *d = dyn_cast<DeclRefExpr>(ae))
          args += ", " + declName(d) + "_b";
        else
          args += ", /*TODO(cuad): non-lvalue pointer adjoint*/ nullptr";
      } else { // computed scalar: temp adjoint, distribute after the call
        std::string t = "_cuad_a" + std::to_string(tmp_++);
        pre += ind + tstr(p->getType()) + " " + t + " = 0;\n";
        args += ", " + t;
        post.push_back({arg, t});
      }
    }
    if (!retSeed.empty()) {
      if (!first)
        args += ", ";
      args += retSeed;
    }
    std::string out = pre + ind + fd->getNameAsString() + "_b(" + args + ");\n";
    for (auto &pr : post)
      pushAdj(pr.first, pr.second, out, ind);
    return out;
  }

  // ---------------- forward primal sweep (with PUSHes) ----------------
  std::string primalLine(const Stmt *s, const std::string &ind) const {
    std::string t = src(s->getSourceRange());
    if (!t.empty() && t.back() == ';')
      t.pop_back();
    return ind + t + ";\n";
  }
  std::string genPrimal(const Stmt *s, int depth) const {
    std::string ind(depth * 2, ' ');
    // value-returning: the return value isn't stored; its inputs are already
    // computed, so drop the return in the forward sweep.
    if (isa<ReturnStmt>(s))
      return "";
    if (const VarDecl *v = tapedAssignTarget(s))
      return ind + "cuad_push(" + v->getNameAsString() + ");\n" +
             primalLine(s, ind);
    // save reused output arrays before this call overwrites them
    if (const CallExpr *ce = asCall(s))
      if (!reusedOutArgs(ce).empty())
        return tapePushCall(ce, ind) + primalLine(s, ind);
    if (const auto *fs = dyn_cast<ForStmt>(s)) {
      std::string init =
          fs->getInit() ? src(fs->getInit()->getSourceRange()) : "";
      if (!init.empty() && init.back() == ';')
        init.pop_back();
      std::string cond = fs->getCond() ? prim(fs->getCond()) : "";
      std::string inc = fs->getInc() ? prim(fs->getInc()) : "";
      std::string out = ind + "for (" + init + "; " + cond + "; " + inc + ") {\n";
      out += genPrimalBody(fs->getBody(), depth + 1);
      out += ind + "}\n";
      return out;
    }
    if (const auto *is = dyn_cast<IfStmt>(s)) {
      std::string out = ind + "if (" + prim(is->getCond()) + ") {\n";
      out += genPrimalBody(is->getThen(), depth + 1);
      out += ind + "}";
      if (is->getElse())
        out += " else {\n" + genPrimalBody(is->getElse(), depth + 1) + ind + "}";
      return out + "\n";
    }
    return primalLine(s, ind);
  }
  std::string genPrimalBody(const Stmt *body, int depth) const {
    std::string out;
    if (const auto *cs = dyn_cast<CompoundStmt>(body))
      for (const Stmt *c : cs->body())
        out += genPrimal(c, depth);
    else
      out += genPrimal(body, depth);
    return out;
  }

  // ---------------- reversed loop header ----------------
  // Reverse a canonical counted loop for (int i=A; i<B or i<=B; i++/++i).
  bool reverseForHeader(const ForStmt *fs, std::string &out) const {
    const auto *ds = dyn_cast_or_null<DeclStmt>(fs->getInit());
    if (!ds || !ds->isSingleDecl())
      return false;
    const auto *vd = dyn_cast<VarDecl>(ds->getSingleDecl());
    if (!vd || !vd->hasInit())
      return false;
    const auto *cond =
        fs->getCond() ? dyn_cast<BinaryOperator>(fs->getCond()->IgnoreImpCasts())
                      : nullptr;
    if (!cond)
      return false;
    std::string i = vd->getNameAsString();
    std::string A = prim(vd->getInit());
    std::string B = prim(cond->getRHS());
    std::string start;
    if (cond->getOpcode() == BO_LT)
      start = "(" + B + ") - 1";
    else if (cond->getOpcode() == BO_LE)
      start = "(" + B + ")";
    else
      return false;
    out = tstr(vd->getType()) + " " + i + " = " + start + "; " + i + " >= (" +
          A + "); " + i + "--";
    return true;
  }

  // ---------------- reversed adjoint sweep ----------------
  std::string reverseStmt(const Stmt *s, int depth) const {
    std::string ind(depth * 2, ' ');
    std::string out;

    if (const auto *rs = dyn_cast<ReturnStmt>(s)) {
      if (rs->getRetValue() && !curRetSeed_.empty())
        pushAdj(rs->getRetValue(), curRetSeed_, out, ind);
      return out;
    }

    if (const auto *ds = dyn_cast<DeclStmt>(s)) {
      // double v = f(u):  reverse via the callee's _b, seeding v_b.
      if (ds->isSingleDecl())
        if (const auto *vd = dyn_cast<VarDecl>(ds->getSingleDecl()))
          if (Act.isVaried(vd) && vd->hasInit() &&
              vd->getType()->isRealFloatingType())
            if (const CallExpr *call = asCall(vd->getInit()))
              if (isUserDiffFn(call->getDirectCallee()))
                return genReverseCall(call, vd->getNameAsString() + "_b", ind);
      for (const Decl *d : ds->decls())
        if (const auto *vd = dyn_cast<VarDecl>(d))
          if (Act.isVaried(vd) && vd->hasInit() &&
              vd->getType()->isRealFloatingType())
            pushAdj(vd->getInit(), vd->getNameAsString() + "_b", out, ind);
      return out;
    }

    // atomicAdd(&loc, v): primal loc += v; adjoint distributes loc's adjoint.
    if (const CallExpr *call = asCall(s))
      if (isNamed(call->getDirectCallee(), "atomicAdd") &&
          call->getNumArgs() == 2) {
          const Expr *a0 = call->getArg(0)->IgnoreParenImpCasts();
          const Expr *lval = nullptr;
          if (const auto *uo = dyn_cast<UnaryOperator>(a0))
            if (uo->getOpcode() == UO_AddrOf)
              lval = uo->getSubExpr();
          if (lval) {
            std::string loc = adjLoc(lval);
            if (!loc.empty())
              pushAdj(call->getArg(1), loc, out, ind);
          }
          return out;
        }

    if (const auto *call = asCall(s))
      if (isUserDiffFn(call->getDirectCallee()))
        // void call; restore any reused output arrays for earlier consumers
        return genReverseCall(call, "", ind) + tapePopCall(call, ind);

    if (const auto *bo = dyn_cast<BinaryOperator>(s))
      if (bo->isAssignmentOp())
        return reverseAssign(bo, depth);

    if (const auto *fs = dyn_cast<ForStmt>(s)) {
      bool recompute = loopHasActiveLocals(fs->getBody());
      std::string hdr;
      if (!reverseForHeader(fs, hdr)) {
        std::string init =
            fs->getInit() ? src(fs->getInit()->getSourceRange()) : "";
        if (!init.empty() && init.back() == ';')
          init.pop_back();
        hdr = init + "; " + (fs->getCond() ? prim(fs->getCond()) : "") + "; " +
              (fs->getInc() ? prim(fs->getInc()) : "");
        if (!recompute)
          out += ind + "// TODO(cuad): non-canonical loop kept in forward order "
                       "(correct only if the body is order-independent)\n";
      }
      out += ind + "for (" + hdr + ") {\n";
      if (recompute) {
        // per-iteration: recompute the body's primal, then reverse it (its
        // locals are private to the iteration, so this needs no cross-iter tape)
        std::vector<const Stmt *> body;
        if (const auto *cs = dyn_cast_or_null<CompoundStmt>(fs->getBody()))
          body.assign(cs->body_begin(), cs->body_end());
        else if (fs->getBody())
          body.push_back(fs->getBody());
        out += genBlock(body, depth + 1);
      } else {
        out += reverseBody(fs->getBody(), depth + 1);
      }
      out += ind + "}\n";
      return out;
    }

    if (const auto *is = dyn_cast<IfStmt>(s)) {
      std::string thenB = reverseBody(is->getThen(), depth + 1);
      std::string elseB =
          is->getElse() ? reverseBody(is->getElse(), depth + 1) : "";
      if (thenB.empty() && elseB.empty())
        return ""; // no active content: nothing to reverse
      out += ind + "if (" + prim(is->getCond()) + ") {\n" + thenB + ind + "}";
      if (!elseB.empty())
        out += " else {\n" + elseB + ind + "}";
      return out + "\n";
    }

    return out;
  }

  std::string reverseAssign(const BinaryOperator *bo, int depth) const {
    std::string ind(depth * 2, ' ');
    std::string loc = adjLoc(bo->getLHS());
    if (loc.empty())
      return "";
    std::string out;

    // lhs = f(args): value-returning cross-call; seed with lhs adjoint.
    if (bo->getOpcode() == BO_Assign)
      if (const CallExpr *call = asCall(bo->getRHS()))
        if (isUserDiffFn(call->getDirectCallee())) {
          const VarDecl *tv = tapedAssignTarget(bo);
          if (tv)
            out += ind + "cuad_pop(" + tv->getNameAsString() + ");\n";
          out += genReverseCall(call, loc, ind);
          out += ind + loc + " = 0;\n";
          return out;
        }

    const VarDecl *tv = tapedAssignTarget(bo);
    if (tv) { // taped local: restore old value, then op-specific adjoint
      std::string v = tv->getNameAsString();
      std::string pr = prim(bo->getRHS());
      out += ind + "cuad_pop(" + v + ");\n";
      std::string snap = "_cuad_b" + std::to_string(tmp_++);
      out += ind + tstr(tv->getType()) + " " + snap + " = " + loc + ";\n";
      switch (bo->getOpcode()) {
      case BO_Assign:
        out += ind + loc + " = 0;\n";
        pushAdj(bo->getRHS(), snap, out, ind);
        break;
      case BO_AddAssign:
        pushAdj(bo->getRHS(), snap, out, ind);
        break;
      case BO_SubAssign:
        pushAdj(bo->getRHS(), "-(" + snap + ")", out, ind);
        break;
      case BO_MulAssign: // v = v*rhs : d/dv_old = rhs, d/drhs = v_old
        out += ind + loc + " = " + mulT(pr, snap) + ";\n";
        pushAdj(bo->getRHS(), mulT(v, snap), out, ind);
        break;
      case BO_DivAssign: // v = v/rhs : d/dv_old = 1/rhs, d/drhs = -v_old/rhs^2
        out += ind + loc + " = (" + snap + ")/(" + pr + ");\n";
        pushAdj(bo->getRHS(),
                "-(" + v + ")*(" + snap + ")/((" + pr + ")*(" + pr + "))", out,
                ind);
        break;
      default:
        out += ind + "// TODO(cuad): unhandled compound assignment\n";
      }
      return out;
    }

    // Non-taped target: an output write (y[i], *p). No stored old value needed.
    switch (bo->getOpcode()) {
    case BO_Assign:
      pushAdj(bo->getRHS(), loc, out, ind);
      out += ind + loc + " = 0;\n";
      return out;
    case BO_AddAssign:
      pushAdj(bo->getRHS(), loc, out, ind);
      return out;
    case BO_SubAssign:
      pushAdj(bo->getRHS(), "-(" + loc + ")", out, ind);
      return out;
    default:
      return ind + "// TODO(cuad): *= or /= on a non-taped target needs a tape\n";
    }
  }

  // Adjoint of a nested body's statements, in reverse order (no primal re-run).
  std::string reverseBody(const Stmt *body, int depth) const {
    std::string out;
    if (const auto *cs = dyn_cast<CompoundStmt>(body)) {
      std::vector<const Stmt *> v(cs->body_begin(), cs->body_end());
      for (auto it = v.rbegin(); it != v.rend(); ++it)
        out += reverseStmt(*it, depth);
    } else {
      out += reverseStmt(body, depth);
    }
    return out;
  }

  // ---------------- scope handling ----------------
  std::string genScope(const std::vector<const Stmt *> &stmts, int depth) const {
    std::string ind(depth * 2, ' ');
    std::string out;
    size_t i = 0;
    while (i < stmts.size()) {
      if (isGuard(stmts[i])) {
        const auto *is = cast<IfStmt>(stmts[i]);
        out += ind + "if (" + prim(is->getCond()) + ") {\n";
        const auto *then = cast<CompoundStmt>(is->getThen());
        std::vector<const Stmt *> inner(then->body_begin(), then->body_end());
        out += genScope(inner, depth + 1);
        out += ind + "}\n";
        ++i;
      } else {
        std::vector<const Stmt *> run;
        while (i < stmts.size() && !isGuard(stmts[i]))
          run.push_back(stmts[i++]);
        out += genBlock(run, depth);
      }
    }
    return out;
  }

  std::string genBlock(const std::vector<const Stmt *> &stmts, int depth) const {
    std::string ind(depth * 2, ' ');
    std::string out;
    for (const Stmt *s : stmts) { // forward primal (with pushes)
      // recompute-loops regenerate their own primal inside the backward loop
      if (const auto *fs = dyn_cast<ForStmt>(s))
        if (loopHasActiveLocals(fs->getBody()))
          continue;
      out += genPrimal(s, depth);
    }
    for (const Stmt *s : stmts) // zero local adjoint accumulators
      if (const auto *ds = dyn_cast<DeclStmt>(s))
        for (const Decl *d : ds->decls())
          if (const auto *vd = dyn_cast<VarDecl>(d))
            if (Act.isVaried(vd)) {
              QualType qt = vd->getType();
              std::string nm = vd->getNameAsString();
              if (Ctx.getAsConstantArrayType(qt)) {
                QualType elem;
                std::string dims = arrayDims(qt, elem);
                if (elem->isRealFloatingType())
                  out += ind + tstr(elem) + " " + nm + "_b" + dims + " = {0};\n";
              } else if (qt->isRealFloatingType()) {
                out += ind + tstr(qt) + " " + nm + "_b = 0;\n";
              }
            }
    for (auto it = stmts.rbegin(); it != stmts.rend(); ++it) // reversed adjoint
      out += reverseStmt(*it, depth);
    return out;
  }
};

} // namespace cuad
