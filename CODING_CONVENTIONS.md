# FFCL coding conventions

The library is named for speed and flexibility. Both are properties of the *interface* as much as the
implementation: a fast algorithm behind an awkward API is not fast to adopt. Every rule below exists to
keep one of those two promises.

## 1. Public API homogeneity

- **One calling convention for a sample range.** A range of samples is `(first, last, n_features)`, never
  `(first, n_samples, n_features)`. The library already passes iterator pairs everywhere; a function that
  takes a pointer and a count is the odd one out and must be converted.
- **`n_features` is a parameter, not a template argument**, unless the caller genuinely knows it at compile
  time. Do not force a compile-time feature count on a caller who only has a runtime one.
- **Every class that takes parameters takes an `Options` struct**, with fluent setters returning `*this`
  and public defaults. No positional constructor arguments beyond the ones the type system already
  constrains.
- **Derived values are computed once, in `Options`, not per call.** A squared radius is stored squared, not
  re-squared on every use.
- **`set_options` is the way to reconfigure** an existing object; a constructor overload taking `Options`
  is provided for convenience.

## 2. Template parameters

- **Deduce what can be deduced.** `DataType` comes from `SamplesIterator`'s value type; do not ask the
  caller to repeat it. A template list should carry only what cannot be inferred.
- **Constrain every template parameter.** C++23: a concept. C++17: a `void_t` trait plus `static_assert`
  with a message that says what was expected. An unconstrained parameter is a bug report waiting to happen.
- **`static_assert` the value-type requirements** (`std::is_trivial_v`, random-access iterator, arithmetic
  feature type) at the top of the class.
- **Prefer compile-time knowledge where it exists.** Under C++26, `n_samples` and `n_features` can be
  template arguments; under C++17 they are runtime. The interface must accept both without a second
  spelling.

### C++17 only: the SFINAE dependency trap

C++23 expresses a per-strategy member with `requires`. The C++17 equivalent is SFINAE, and it has a trap
the C++23 branch does not.

SFINAE protects **template argument deduction**. A member function template's default template argument
is substituted when the **class** is instantiated, not when the member is called. A condition that
depends only on the class parameter therefore fails at class instantiation, outside SFINAE, as a hard
error pointing at `<type_traits>` rather than at the call:

```cpp
// Broken: `Algo<char>` alone fails to compile, even if `dual_step` is never called.
template <typename Traverser>
struct Algo {
    template <typename ForwardedIndexer, typename = std::enable_if_t<is_dual_traverser_v<Traverser>>>
    auto dual_step(ForwardedIndexer&& indexer) const;
};
```

Make the condition depend on the member's own parameter. Moving it to the return type does not help on
its own: a return type that names only the class parameter is substituted when the class is
instantiated too, and fails the same way.

```cpp
// Works: the `is_same_v` is a dependency hook, not a real constraint.
template <typename ForwardedIndexer,
          typename std::enable_if_t<is_dual_traverser_v<Traverser> &&
                                    std::is_same_v<std::decay_t<ForwardedIndexer>, Indexer>, bool> = true>
auto dual_step(ForwardedIndexer&& indexer) const;

// Also works: the defaulted parameter makes the return type depend on the member's own parameter.
template <typename ForwardedIndexer, typename DependentTraverser = Traverser>
auto dual_step(ForwardedIndexer&& indexer) const
    -> std::enable_if_t<is_dual_traverser_v<DependentTraverser>, MSTType>;

// Broken as well: `Algo<char>` fails here exactly as in the first example.
template <typename ForwardedIndexer>
auto dual_step(ForwardedIndexer&& indexer) const -> std::enable_if_t<is_dual_traverser_v<Traverser>, MSTType>;
```

The hook looks redundant and will be deleted by someone tidying the file. Comment it.

## 3. Strategy selection

- **The user switches strategy by changing one template argument**, e.g. `DBSCAN<TreeIndexer>` versus
  `DBSCAN<GridIndexer>`, or `HDBSCAN<TreeIndexer, SingleTreeTraverser<TreeIndexer>>` versus the default
  dual-tree traverser. This must cost nothing at runtime and must not change the rest of the call site.
- **Constrain on the capability the algorithm needs, not on the structure's type.** Two capabilities:
  `radius_index` (radius / range search) and `knn_index` (k nearest neighbours). `DBSCAN` requires
  `radius_index` only; `HDBSCAN` requires `knn_index`. A tree models both, a grid models `radius_index`.
  A new structure joins by modelling a capability, and no algorithm is reimplemented for it.
- **Capabilities are structural, never nominal.** Any type with the right members models the capability;
  it does not inherit from anything. C++23: a concept. C++17: a `void_t` detection trait plus a
  `static_assert` whose message names the missing operation. Keep the names and the detected signatures
  identical across the branches.
- **Do not force a capability a structure cannot serve.** A grid cannot answer k-NN; it models
  `radius_index` and `HDBSCAN` rejects it at compile time with a clear message. A slow fallback or a
  runtime throw is worse than a compile error.
- **Align the interfaces where they genuinely overlap** (construction, the sample range, `n_features`,
  rebuild) and let them differ where they must. Document in each header which capabilities the structure
  models.
- **Dispatch at compile time when the type is known**, at runtime when it is not. `DBSCAN<Indexer>` uses
  the indexer it is given. `DBSCAN` with no template argument inspects the dataset; feature type,
  feature count, radius; and picks a structure, the grid or the tree, falling back to the tree when the
  data's extent is too large for the grid's cell keys. The thread count then picks the algorithm inside
  the tree strategy.
- **Specialised classes stay usable directly.** A user who already holds a grid or a tree constructs
  `GridDBSCAN` or `TreeDBSCAN` and calls it. The dispatcher is a convenience, not a gate.
- **One public name per operation across all strategies.** `predict` is `predict` whether the strategy is
  a grid, a tree or a frontier walk. Never `predict_grid`, `predict_tree`, `predict_frontier` in the public
  surface; those are private helpers at most.

## 4. Class structure

- **A class with more than one strategy is several classes.** If a file accumulates private functions that
  implement different algorithms behind one public entry point, split them into specialised classes with
  the same public interface, and let the entry point dispatch.
- **Declaration first, implementation after the class.** The class body holds signatures and data members;
  member definitions follow it in the same header. No inline bodies in the class unless they are one line.
- **Constants are scoped by a namespace, never at file scope in the global namespace.** Private-in-class is a
  preference, not a rule: use it when the constant is a detail of one class and it is trivial to place
  there; leave it in the namespace when moving it would need a forward declaration, a template dance, or a
  second definition, or when several classes in the header share it. Do not contort the code for it.
- **Banner comments are a smell.** A `// ==== Section ====` separator means the file has grown several
  responsibilities; refactor instead of labelling.

## 5. Inheritance

- **CRTP over virtual functions.** Static dispatch, no vtable, no indirection in the inner loop. A virtual
  interface is acceptable only where the concrete type genuinely cannot be known at the call site.
- **No virtual destructors, no `std::function` in a hot path.**
- **No CRTP *interface* base classes.** A capability is expressed as a concept or a detection trait, not
  as a base the user must derive from: it stays structural, needs no derived-type template argument, and
  lets a type model several capabilities without multiple inheritance.
- **A CRTP mixin is allowed for shared *implementation*** (storage, accessors, `Options` plumbing), only
  where the duplication is real, and only as an implementation detail. A mixin provides code; a trait
  provides a requirement. The user never derives from a mixin to become an indexer.

## 6. Naming

- **Name the thing, not its type.** `cell_index`, not `cell`. `sample_index`, not `index`.
- **Suffix iterators with `_it`**, pointers with `_ptr`, and indices with `_index`. A range is
  `_first` / `_last`; counts are `_count`, sizes `_size`.
- **Never abbreviate the suffix.** `_idx`, `_ind`, `_pos`, `_num`, `_cnt` and `_val` are not used:
  write `_index`, `_position`, `_count`, `_value`. The three suffixes `_it`, `_ptr` and `_index` are
  the only shorthand, and they are fixed spellings, not a licence to abbreviate anything else.
- **`_it` and `_ptr` name the object, not the type.** `neighbour_it` is an iterator, `distances_ptr` is
  a pointer; do not write `it` or `ptr` alone.
- **Spell out abbreviations** that are not universal (`neighbours`, not `nbrs`; `predictions`, not `preds`).
- **`i`, `j`, `k` are for loop counters only**, and only in a scope of a few lines.
- **Type aliases are PascalCase**, suffixed `Type`: `DataType`, `ValueType`, `IndexType`, `IndexerType`,
  `SamplesIteratorType`, `DistanceType`, `BoundType`, `SegmentType`. The C++ standard library uses
  snake_case for *trait* members (`value_type`, `iterator_category`); these are aliases on a concrete
  class, and the library's own convention wins. Never mix the two in one class.

## 7. Comments

- **Describe the current state.** No history, no "previously", no "used to", no changelog in a comment.
- **No other libraries in library prose.** A benchmark or a test may name a reference implementation; a
  header may not.
- **Document the contract, not the mechanism**: what the caller must guarantee, what is returned, what is
  thrown, what is undefined.
- **No superlatives.** "Competitive" is fine; "very", "extremely", "blazing" are not.
- **A comment that restates the code is noise.** A comment that explains a non-obvious choice is required.

## 8. Correctness and validation

- **Validate shape, range and distinctness; do not validate values.** The caller owns the numbers. A NaN,
  an infinity or an overflow is a precondition, documented as such.
- **Where a value check exists, it is behind `FFCL_VALIDATE_INPUT`** (default on), so a deployment can
  compile it away. Never make a value check unconditional.
- **Never put a check inside a loop whose values accumulate.** A check once, when the input arrives, is
  acceptable; a check per distance or per iteration is not.
- **Throw `std::invalid_argument`** for a violated precondition, with a message that names the parameter
  and the constraint.

## 9. Performance discipline

- **No change lands without a measurement.** State the before and after on a named benchmark row.
- **A refactor must not regress.** A pure restructuring should land within noise; if it does not, say why.
- **Reserve before a loop that grows a container.** Prefer a single allocation over a reallocation chain.
- **Keep the hot loop free of branches that can hoist.** Dispatch outside, not inside.

## 10. Tests

- **Every fix gets a test that fails without it.**
- **Prefer a brute-force oracle** over a hand-written expected value: a second, obviously-correct
  implementation compared on generated input catches far more than a literal.
- **A test asserts; it does not print.** If a property cannot be tested without flakiness (a random
  distribution's bias), test the interface and the constraints instead; range, determinism under a fixed
  seed, edge cases.
- **Hand-built fixtures are better than datasets** when the geometry can be made small enough to verify by
  eye. Use a dataset only when the property is genuinely emergent.
- **Degenerate input is a test case**: empty, one sample, all duplicates, non-finite coordinates, extreme
  magnitudes, zero and oversized parameters.
- **Guard a test that depends on an option** with `#if` on that option rather than deleting it.

## 11. Build

- `-Wall -Wextra -Werror -Wfatal-errors -Wpedantic -Wfloat-equal -Wshadow` on every build type, Debug
  included, for this project's own targets.
- Zero warnings under g++ and clang, with libstdc++ and libc++.
- `FFCL_VALIDATE_INPUT`, `THREADS_ENABLED` and `VERBOSE` are PUBLIC usage requirements of the `ffcl`
  target; a consumer must not have to set them by hand.
- Every public header compiles without those macros, under `-Wundef` and the warning set, with and
  without OpenMP: test a macro with `defined(...)` first, or give it a default where it is defined. The
  `ffcl_header_macro_check_serial` and `ffcl_header_macro_check_openmp` targets check it in every build.
- Warnings are applied **per target**, never globally, so a dependency is not built with this project's
  `-Werror`.

## 12. Formatting

- `.clang-format` in the repository root governs. **The whole tree is expected to be clang-format clean**:
  a file that would reformat is a file a past change failed to format, not a file with its own style.
- **A file you change is reformatted whole**, not just the lines you touched, so it leaves the change
  uniformly formatted. Do not reformat a file you did not otherwise change.
- Use **clang-format 23** across a branch; the formatters disagree on `requires` clauses and template
  line-breaking, so mixing versions produces a second churn.
- 120 columns.

## 13. What a change must come with

- A test that fails before it and passes after.
- A benchmark row, or an explicit statement that the change is not on a hot path.
- A README update if a public signature, a default or a documented behaviour moved.
