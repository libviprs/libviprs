.PHONY: ci fmt clippy test miri loom doc native-dwg

# The features CI's Check & Lint job runs clippy against, which is exactly the
# `lint: true` rows of `EXPECTED` in `tests/ci_feature_coverage.rs`. That file
# asserts this list matches, so the local gate and the hosted one cannot drift.
#
# Three of the thirteen rows are deliberately absent, each for a reason the table
# states: `s3` is the deprecated alias for `object-store-sink` and enables
# nothing else; `pdfium-static` builds PDFium from source and no libviprs code
# is gated on it; `test-util` only exposes existing doubles to dependents.
LINTED_FEATURES := pdfium object-store-sink tracing avif svg jxl packfile serde jp2k jbig2 dwg-acadrust pvec-normalized pvec-spline pvec-raster pvec-write pvec-convert pvec-raster-thumbnail

## The gate: the real CI job list, in the container, over a tree provisioned
## from git.
##
## This used to read `ci: fmt clippy test doc miri loom`, six hand-written
## targets standing in for the eight jobs the two workflows actually run. By
## the time anyone compared the two lists they had drifted in six separate
## places at once: no MSRV job, no integration job, no pdfium-render source
## audit, `make test` running one of the Test job's nine cells, `make clippy`
## missing the `cargo build --features s3` cell, and `make loom` running one of
## the Loom job's two invocations. Every one of those is a way to run the
## documented gate, see green, and get a red push.
##
## So the list is not written here any more. `tools/local-ci.py` reads the
## workflow files and runs what is in them, which is the property a second copy
## can never have: add a step to ci.yml and it runs here next time, with no
## other place to update. It also provisions the tree from git rather than
## bind-mounting it, which is what makes a local green mean something on a
## case-insensitive host; the tool's own docstring has that story.
##
## `merge-gate.yml`'s Miri job carries a job-level `if:`. The tool refuses to
## evaluate it rather than guess, and reports it HELD, so `make miri` runs it
## here on this machine's pinned nightly exactly as it did before.
## `tests/local_gate_is_the_job_list.rs` holds this recipe to that shape.
ci:
	tools/local-ci.py
	tools/local-ci.py --workflow merge-gate.yml
	$(MAKE) miri
	@echo ""
	@echo "All CI checks passed."

## The native DWG cells (issue #1295). They need the pinned libviprs-dep archive
## from the network, so they are not part of `ci`: `tools/scheduled-native-dwg.sh`
## runs this on MARS every night, and you can run it by hand before touching the
## DWG path. `tests/local_gate_native_dwg_1295.rs` holds the two apart.
native-dwg:
	tools/local-ci.py --workflow native-dwg.yml

## Build the docs and fail on any bad intra-doc link (Docs job).
##
## This and the four targets below it are host-native spot checks for
## iterating, not the gate. They run one job's commands, on this machine's
## architecture and filesystem, against the working tree including whatever
## in it is untracked. `make ci` is the gate.
## Runs with every feature so the gated surface resolves (issue #146).
## `private_intra_doc_links` and `redundant_explicit_links` are both
## warn-by-default: a link to a `pub(crate)` item renders as inert bracketed
## text on docs.rs, and a redundant explicit target is noise that hides the
## next real warning. Both passed the gate until issues #697 and #795.
## `tests/doc_link_gate.rs` holds this line and the workflow's together.
doc:
	@echo "==> cargo doc (deny broken, private and redundant intra-doc links)"
	RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links -D rustdoc::private_intra_doc_links -D rustdoc::redundant_explicit_links" cargo doc --no-deps --all-features

## Check formatting (Check & Lint job)
fmt:
	@echo "==> cargo fmt --check"
	cargo fmt -- --check

## Run clippy over every feature CI lints, because code behind a cfg nobody
## names is linted by nothing. `main` was red under `packfile` and neither gate
## could see it (issue #844). #816 closed the CI half; this closes the local
## half, which matters more here because the handover says the local gate is
## authoritative and GitHub Actions is not.
##
## One invocation per feature rather than `--all-features`, because a feature
## can be red only in combination with the default set and `--all-features`
## would not say which one.
clippy:
	@echo "==> cargo clippy"
	RUSTFLAGS="-Dwarnings" cargo clippy --all-targets -- -D warnings
	@for f in $(LINTED_FEATURES); do \
		echo "==> cargo clippy ($$f)"; \
		RUSTFLAGS="-Dwarnings" cargo clippy --all-targets --features $$f -- -D warnings || exit 1; \
	done
	@echo "==> cargo clippy (pdfium,pvec-raster-thumbnail)"
	RUSTFLAGS="-Dwarnings" cargo clippy --all-targets --features pdfium,pvec-raster-thumbnail -- -D warnings

## Run tests (Test job)
test:
	@echo "==> cargo test"
	RUSTFLAGS="-Dwarnings" cargo test

## The nightly `make miri` uses. It is a dated toolchain rather than the
## floating `nightly` on purpose, and the reason is the whole of #675's first
## review finding: bare `+nightly` on this machine resolves to 1.96.0-nightly
## (2026-03-13), which is *below* the crate's 1.99 MSRV, so cargo refuses to
## build before Miri is ever reached. The workflow file used to carry a comment
## saying Miri "cannot run on the dev machine" for exactly that reason, and
## replacing that sentence with "it runs again" while leaving the recipe on
## `+nightly` swapped one unverified claim for another.
##
## Override it when a newer nightly is what you want:
##
##   make miri MIRI_TOOLCHAIN=nightly
##
## The recipe checks whatever it resolves to against the MSRV read out of
## `Cargo.toml`, so a toolchain that cannot work says so in one line instead of
## printing the MSRV refusal once per target.
MIRI_TOOLCHAIN ?= nightly-2026-08-20

## Run Miri (Miri job)
##
## This is the local mirror of the `miri` job in
## `.github/workflows/merge-gate.yml`. The flags have to match it, and
## `tests/miri_invocation_parity.rs` fails if they drift. The workflow carries
## the reasoning for each one; the short version is that `-A deprecated` and
## `-A deprecated_in_future` keep a nightly-only deprecation from stopping the
## crate compiling under Miri (#643, and still there after #1157 for the next
## one), and
## There is no sha2 backend pin any more. `--cfg sha2_backend="soft"` used to
## keep the run off sha2's aarch64 NEON path, which aborted it on a Stacked
## Borrows violation about 30 seconds in (#707). sha2 0.11.1 fixed the loads
## and `Cargo.toml` now floors the dependency there (#1248), so the NEON path
## is checked rather than avoided.
##
## What this cannot mirror is the compiler. The hosted job resolves whatever
## `dtolnay/rust-toolchain@nightly` gives it on the day, and this pins a date,
## so the two run the same command and the same flags on different nightlies.
## Treat a local green as evidence about the crate, not as a prediction of the
## hosted run.
##
## The long filter list is the point rather than an accident: `cargo miri test`
## with no filter does not finish on this crate, and the workflow carries the
## measurements and the reason each excluded module is excluded. The list is
## held against the workflow's, in both directions, by
## `tests/miri_invocation_parity.rs`, so add a module in both places or in
## neither.
##
## Five of the exclusions are this machine's rather than the crate's. Anything
## that decodes a JPEG reaches `zune-jpeg`'s NEON IDCT, which is unconditional
## on aarch64, and Miri does not implement `llvm.aarch64.neon.sqxtn.v4i16` or
## `llvm.aarch64.neon.sqshrun.v4i16`. The hosted runner is x86_64 and has no
## NEON path compiled in, so it could probably run those five; they stay out of
## both invocations so that a local green and a hosted green keep meaning the
## same thing.
miri:
	@echo "==> cargo +$(MIRI_TOOLCHAIN) miri test"
	@msrv=$$(sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml | head -1); \
	have=$$(rustc +$(MIRI_TOOLCHAIN) --version 2>/dev/null | awk '{print $$2}'); \
	if [ -z "$$have" ]; then \
		echo "error: toolchain '$(MIRI_TOOLCHAIN)' is not installed. Install it, or pick another with 'make miri MIRI_TOOLCHAIN=<name>'." >&2; \
		exit 1; \
	fi; \
	if [ "$$(printf '%s\n%s\n' "$$msrv" "$$have" | sort -V | head -1)" != "$$msrv" ]; then \
		echo "error: toolchain '$(MIRI_TOOLCHAIN)' is rustc $$have, below this crate's MSRV of $$msrv. Cargo refuses to build it, so Miri never runs. Pick a newer nightly with 'make miri MIRI_TOOLCHAIN=<name>'." >&2; \
		exit 1; \
	fi; \
	cargo +$(MIRI_TOOLCHAIN) miri --version >/dev/null 2>&1 || { \
		echo "error: miri is not installed for '$(MIRI_TOOLCHAIN)'. Run 'rustup component add miri --toolchain $(MIRI_TOOLCHAIN)'." >&2; \
		exit 1; \
	}
	RUSTFLAGS='-A deprecated -A deprecated_in_future' cargo +$(MIRI_TOOLCHAIN) miri test --lib -- analyze:: avif:: bands:: cancel:: checksum:: codec:: composite:: dedupe:: encode_tiff:: exr:: extensions:: frames:: freqfilt:: geo:: hex:: jp2k:: jxl:: level_walk:: manifest:: mat:: nifti:: pixel:: radiance:: raster_ops:: resize:: resume:: retry:: sink:: svg:: sync_queue:: textio:: webp::

## Run Loom concurrency tests (Loom job)
loom:
	@echo "==> loom tests"
	RUSTFLAGS="--cfg loom" cargo test --lib loom_tests
