# CHANGELOG

<!-- version list -->

## v0.3.1 (2026-12-18)

### Bug Fixes

- Derived outputs carry a key, on arkitekt 19.9, rekuest 19.7 and mikro 16.2
  ([`586b716`](https://github.com/arkitektio/path-sam/commit/586b716c1c861db096ba988b707abceb904a22a2))


## v0.3.0 (2026-11-30)

### Bug Fixes

- Runs on mikro 15.2
  ([`de47c60`](https://github.com/arkitektio/path-sam/commit/de47c607217171df2fe41b324004959e82c8fde9))

### Features

- The lens picker uses lenses_related_to
  ([`d1799eb`](https://github.com/arkitektio/path-sam/commit/d1799eb0e430282fdf1a7a6e0c1aa7674f13745d))


## v0.2.14 (2026-11-24)

### Bug Fixes

- Build on arkitekt 18.5.2, rekuest 18, arkitekt-spec 13 and mikro 14.2
  ([`736f2d3`](https://github.com/arkitektio/path-sam/commit/736f2d389df08582415f3fc7cc3face62b85cad6))


## v0.2.13 (2026-11-16)

### Bug Fixes

- Release an image built on arkitekt 18
  ([`01e46a1`](https://github.com/arkitektio/path-sam/commit/01e46a1f81589a341f3269a23cad2a6727f188b8))

### Build System

- Lock arkitekt 18
  ([`b5997af`](https://github.com/arkitektio/path-sam/commit/b5997afa3112453929f15657cfbacfd9204438a2))


## v0.2.12 (2026-11-15)

### Bug Fixes

- **deps**: Arkitekt 17 and arkitekt-spec 11
  ([`ba4fe84`](https://github.com/arkitektio/path-sam/commit/ba4fe842ce7267fed52deab40042d02c46d937c0))


## v0.2.11 (2026-11-15)

### Bug Fixes

- Publish the release its tag push kept back
  ([`1f6496c`](https://github.com/arkitektio/path-sam/commit/1f6496ce15e5cb9925db0a47f2b927f95c4aaf2d))


## v0.2.10 (2026-11-15)

### Bug Fixes

- **deps**: Rekuest 15.0.1 and arkitekt-runtime 10.0.1
  ([`a0cb2ff`](https://github.com/arkitektio/path-sam/commit/a0cb2ff8ee83188fb9bd6139dcbcf297f0e7d4cc))


## v0.2.9 (2026-11-15)

### Bug Fixes

- **deps**: Arkitekt 16, on agent protocol 2
  ([`8b387c3`](https://github.com/arkitektio/path-sam/commit/8b387c3bd49947c16c931e6c95bf0e908925b80c))


## v0.2.8 (2026-11-10)

### Bug Fixes

- Test stubs offer xarray_data, as mikro 13 lenses do
  ([`6961dd5`](https://github.com/arkitektio/path-sam/commit/6961dd564e6c54e2a51cd275151962dada8fa5d4))

- **deps**: Arkitekt 14.1.0 and mikro 13, with the Open in Arkitekt badge
  ([`1de8653`](https://github.com/arkitektio/path-sam/commit/1de8653451a6ffe5a7e42dba113240cb5d4b707c))


## v0.2.7 (2026-11-03)

### Bug Fixes

- Build on arkitekt 13.1.0
  ([`7de88ff`](https://github.com/arkitektio/path-sam/commit/7de88ffb2102f3ef3cf0efbbfb5129884e488042))


## v0.2.6 (2026-11-03)

### Bug Fixes

- Read the voxel size the server resolves for a lens
  ([`39b815d`](https://github.com/arkitektio/path-sam/commit/39b815dc750a3b9c6dbce1066d8bd3548be9e2cc))

### Refactoring

- Adopt Python 3.11 typing (X | None, builtin generics, collections.abc)
  ([`41d1167`](https://github.com/arkitektio/path-sam/commit/41d11679da6682c4821f25ebc197ab1abdf28e9e))


## v0.2.5 (2026-11-01)

### Bug Fixes

- Release an image built on arkitekt 13.0.0
  ([`0633dd1`](https://github.com/arkitektio/path-sam/commit/0633dd16e5b17991d6c9bffd3a11b2b4a0a1f0a2))

### Build System

- Lock arkitekt 13.0.0
  ([`c62eb06`](https://github.com/arkitektio/path-sam/commit/c62eb066de93ad2776244e9c9e08db1f3fd2bf96))


## v0.2.4 (2026-11-01)

### Bug Fixes

- Release an image built on arkitekt 12.1.0
  ([`8373c94`](https://github.com/arkitektio/path-sam/commit/8373c944f8f0447d5fafda7ee89d59a2e38ec027))

### Build System

- Lock arkitekt 12.1.0
  ([`41659da`](https://github.com/arkitektio/path-sam/commit/41659da4fe1b36560fcc3409b6a0014614cc8151))


## v0.2.3 (2026-10-28)

### Bug Fixes

- Release an image built on arkitekt 10.0.2
  ([`f1831d0`](https://github.com/arkitektio/path-sam/commit/f1831d0d95abbef8a372687aeae3ffe1bcebe2e1))

### Build System

- Lock arkitekt 10.0.2
  ([`961e56e`](https://github.com/arkitektio/path-sam/commit/961e56e2b8403a10a845db7e5fff8a477b701cec))


## v0.2.2 (2026-10-28)

### Bug Fixes

- The recorded manifest carries the scopes a run asks for (arkitekt 10.0.2)
  ([`f70ab9d`](https://github.com/arkitektio/path-sam/commit/f70ab9d13e2f378bae116b84f1c85cc8a43a9371))


## v0.2.1 (2026-10-28)

### Bug Fixes

- Record the scopes a run asks for (arkitekt 10.0.1)
  ([`e6908f6`](https://github.com/arkitektio/path-sam/commit/e6908f606f556854b875f022de67bdec5e1d91d0))


## v0.2.0 (2026-10-28)

### Features

- Ask for the scopes the clients need, on arkitekt 10
  ([`b0956a5`](https://github.com/arkitektio/path-sam/commit/b0956a5e339a247fa9dfc56fc8d9ae8409d6def7))


## v0.1.0 (2026-10-28)

- Initial Release
