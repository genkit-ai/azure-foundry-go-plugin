# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.10.2](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.10.1...v1.10.2) (2026-12-28)

### ⚙️ Continuous Integration

* **deps:** bump golangci/golangci-lint-action from 9.3.0 to 10.0.0 ([#122](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/122)) ([39c6225](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/39c6225835d3c01579ff4f87658b79461816f1a4))

## [1.10.1](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.10.0...v1.10.1) (2026-11-09)

### 🐛 Bug Fixes

* **deps:** patch vulnerable transitive npm dependencies ([#113](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/113)) ([69786ee](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/69786eecaeea065be66eb797f03098813dfd4023))

## [1.10.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.9.0...v1.10.0) (2026-10-20)

### 🚀 Features

* add ClientOptions for advanced client wiring ([#103](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/103)) ([9db5822](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/9db5822dbbb3a26eb79717a387289d2816c0d277)), closes [#69](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/69)
* support Microsoft Foundry Models through the OpenAI v1 endpoint ([#102](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/102)) ([d24dcc2](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/d24dcc28a46ab4ef7ae4d988f7eafb5f4da2ecea)), closes [#69](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/69)

### 📚 Documentation

* refresh README and examples for Foundry Models and client options ([#106](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/106)) ([1f5d6b9](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/1f5d6b9b17380a8459b54a83d112d23ef4b99682)), closes [#69](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/69)

### 🚨 Tests

* add an opt-in live-test matrix ([#105](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/105)) ([7d26054](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/7d260548d662aabe7808bc478ea7b5c1bbbb0f9d)), closes [#69](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/69)
* expand unit coverage for media, transcription, and routing ([#104](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/104)) ([13a94ce](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/13a94ce4f20c933ce72d971cc055978dd0c9d50b)), closes [#69](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/69) [#69](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/69)

## [1.9.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.8.0...v1.9.0) (2026-07-30)

### 🚀 Features

* add model capability registry ([#77](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/77)) ([e4916f3](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/e4916f3b0e9eba29d5f048ec6712a49e4c7925fe))

## [1.8.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.7.0...v1.8.0) (2026-07-27)

### 🚀 Features

* **generate:** expand per-call generation config ([#72](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/72)) ([#74](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/74)) ([d01cb77](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/d01cb77cb8a8928730c5616fe2ed92bd66ae6ba4))

## [1.7.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.6.0...v1.7.0) (2026-07-24)

### 🚀 Features

* **generate:** support named tool choice ([#73](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/73)) ([8712ee1](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/8712ee1defe32b9d791d327a53ed84b7f3d96429))

## [1.6.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.5.0...v1.6.0) (2026-07-23)

### 🚀 Features

* **generate:** expand per-call generation config ([#72](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/72)) ([610c095](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/610c0957bab4953c844d2abe4255dff191243f7b))

## [1.5.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.4.2...v1.5.0) (2026-07-22)

### 🚀 Features

* wire model type and max token defaults ([#71](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/71)) ([e06b954](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/e06b954c3b597bf2476f8a370c6eddac4977367b))

## [1.4.2](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.4.1...v1.4.2) (2026-07-22)

### 📦 Code Refactoring

* split Azure AI Foundry plugin into focused files ([#70](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/70)) ([30c9424](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/30c9424e818e2d0ec874362a661fb346e7330ccd))

## [1.4.1](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.4.0...v1.4.1) (2026-07-20)

### ⚙️ Continuous Integration

* **deps:** bump actions/setup-go from 6 to 7 ([#67](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/67)) ([6cd2d5b](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/6cd2d5badc887bf1ea5d90dac05982c8ba97177c))
* **deps:** bump actions/setup-node from 6 to 7 ([#66](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/66)) ([cab827f](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/cab827fdf6619ee97ae3d94d2bd7f4607846dd43))

## [1.4.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.3.6...v1.4.0) (2026-07-06)

### 🚀 Features

* decode request config into typed structs ([#64](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/64)) ([e544a6c](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/e544a6c91e692879c1f9d8b93b91912ccea05bd3))

## [1.3.6](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.3.5...v1.3.6) (2026-07-06)

### 🐛 Bug Fixes

* bump version ([ea79895](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/ea798957e3a6ebfdb0275e5e3567cc892e4191a4))

## [1.3.5](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.3.4...v1.3.5) (2026-07-06)

### 🐛 Bug Fixes

* refresh indirect dependencies ([#62](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/62)) ([57693d0](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/57693d044dcffdfd8b9f03e33c9cefc119d4ab00))

## [1.3.4](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.3.3...v1.3.4) (2026-07-06)

### 🐛 Bug Fixes

* surface reasoning, real finish reason, and usage in streaming ([#61](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/61)) ([9ce8cbf](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/9ce8cbf57615cd66f4abb4adcc884a69566feb63))

## [1.3.3](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.3.2...v1.3.3) (2026-06-29)

### ⚙️ Continuous Integration

* **deps:** bump actions/cache from 5 to 6 ([#60](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/60)) ([ef89ae9](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/ef89ae9d0305af22ca4a301b05c3692fa3f4d665))

## [1.3.2](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.3.1...v1.3.2) (2026-06-22)

### ⚙️ Continuous Integration

* **deps:** bump actions/checkout from 6 to 7 ([#54](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/54)) ([0e33e8d](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/0e33e8d61223da28cf9a49f07d78952b5da30a69))

## [1.3.1](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.3.0...v1.3.1) (2026-06-15)

### 🐛 Bug Fixes

* Kimi tool capability inference ([#53](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/53)) ([9642815](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/96428155ff1d9291d36cf5a7995169c460b62e54))

## [1.3.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.2.1...v1.3.0) (2026-04-04)

### 🚀 Features

* align workflow Go versions with go 1.25 requirement ([#1](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/1)) ([#38](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/38)) ([8e599c5](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/8e599c5eb4868b64caff0c0f47ec8e899acb5c51))
* upgrade dependencies to support latest openai release ([#37](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/37)) ([0413568](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/0413568c6245e86593b819d432987e8fa49173e8))

### 🐛 Bug Fixes

* release ([5c8266c](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/5c8266cdc10db39037d9105258b6a63b902f8a73))

## [1.2.1](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.2.0...v1.2.1) (2026-02-23)

### ⚙️ Continuous Integration

* **deps:** bump goreleaser/goreleaser-action from 6 to 7 ([#22](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/22)) ([c9f2024](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/c9f2024506780838bc5aa2002ef62148023bf486))

## [1.2.0](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.1.6...v1.2.0) (2026-02-11)

### 🚀 Features

* add reasoning effort configuration to model request ([#20](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/20)) ([53af95f](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/53af95f8fd997bd2d633f2e969455397880195f0))
* force release ([758a741](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/758a741b8b4ad8513ea88915e903ae0bb8ab212f))

### 🐛 Bug Fixes

* added licencese ([b1b411c](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/b1b411cd6dedeec42b3cb0f90162b7ca4cd48e8f))

### ⚙️ Continuous Integration

* **deps:** bump actions/checkout from 4 to 6 ([#17](https://github.com/genkit-ai/azure-foundry-go-plugin/issues/17)) ([f7fb6d6](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/f7fb6d6bd69affd6e1dc01a724ed0bc72cc5345a))

## [1.1.6](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.1.5...v1.1.6) (2026-01-27)

### 🐛 Bug Fixes

* release ([b3d8bf6](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/b3d8bf6d34845abef824274e01f9711599d89303))

## [1.1.5](https://github.com/genkit-ai/azure-foundry-go-plugin/compare/v1.1.4...v1.1.5) (2026-01-26)

### 🐛 Bug Fixes

* release ([9c4fef7](https://github.com/genkit-ai/azure-foundry-go-plugin/commit/9c4fef7dfb5ed7ae01a443cfc829ff9f69a8fb62))

## [1.1.4](https://github.com/xavidop/genkit-azure-foundry-go/compare/v1.1.3...v1.1.4) (2025-12-15)

### ⚙️ Continuous Integration

* **deps:** bump actions/cache from 4 to 5 ([#6](https://github.com/xavidop/genkit-azure-foundry-go/issues/6)) ([292ae44](https://github.com/xavidop/genkit-azure-foundry-go/commit/292ae44ae51dbe7d378865da2a112308a25ad909))

## [1.1.3](https://github.com/xavidop/genkit-azure-foundry-go/compare/v1.1.2...v1.1.3) (2025-12-08)

### ⚙️ Continuous Integration

* **deps:** bump actions/checkout from 4 to 6 ([#3](https://github.com/xavidop/genkit-azure-foundry-go/issues/3)) ([8411198](https://github.com/xavidop/genkit-azure-foundry-go/commit/84111981c25de961304ad425c7f27670eb3609a8))
* **deps:** bump github/codeql-action from 3 to 4 ([#5](https://github.com/xavidop/genkit-azure-foundry-go/issues/5)) ([42d0f93](https://github.com/xavidop/genkit-azure-foundry-go/commit/42d0f9300fed3aa4bfe9ef5855a701e9af741133))

## [1.1.2](https://github.com/xavidop/genkit-azure-foundry-go/compare/v1.1.1...v1.1.2) (2025-12-03)

### 🐛 Bug Fixes

* lint issus ([1a62acd](https://github.com/xavidop/genkit-azure-foundry-go/commit/1a62acdcd14aa24bc9d8972c9fddf349c4414cd5))

## [1.1.1](https://github.com/xavidop/genkit-azure-foundry-go/compare/v1.1.0...v1.1.1) (2025-12-03)

### 🐛 Bug Fixes

* added copyright ([3e7a97e](https://github.com/xavidop/genkit-azure-foundry-go/commit/3e7a97edcb265b493b9aca40da4e0dd8e21d15e1))

## [1.1.0](https://github.com/xavidop/genkit-azure-foundry-go/compare/v1.0.3...v1.1.0) (2025-12-03)

### 🚀 Features

* added tts, stt y image generation ([02ad7cf](https://github.com/xavidop/genkit-azure-foundry-go/commit/02ad7cf07527a1d5eb4359cea3550957387b53d7))

## [1.0.3](https://github.com/xavidop/genkit-azure-foundry-go/compare/v1.0.2...v1.0.3) (2025-12-03)

### 🐛 Bug Fixes

* vision working ([4d17031](https://github.com/xavidop/genkit-azure-foundry-go/commit/4d170312b093f6409055c653e370c64e3627de69))

## [1.0.2](https://github.com/xavidop/genkit-azure-foundry-go/compare/v1.0.1...v1.0.2) (2025-12-02)

### 🐛 Bug Fixes

* remoev firebase from docs ([12e7243](https://github.com/xavidop/genkit-azure-foundry-go/commit/12e72431583f368401290f37a52bcc433b05244b))

## [1.0.1](https://github.com/xavidop/genkit-azure-foundry-go/compare/v1.0.0...v1.0.1) (2025-12-02)

### 🐛 Bug Fixes

* bump golang.org/x/crypto ([#2](https://github.com/xavidop/genkit-azure-foundry-go/issues/2)) ([6523aca](https://github.com/xavidop/genkit-azure-foundry-go/commit/6523aca7c9d8f38b089a3029be0a8dc15f6ca514))
* codeql and remove unused code ([197c639](https://github.com/xavidop/genkit-azure-foundry-go/commit/197c639b0729aee5feaad9a512e8ca13fc44673e))
* force publish ([bfc5f65](https://github.com/xavidop/genkit-azure-foundry-go/commit/bfc5f6526b15e43b8645e49dfc832a5bce58485e))
* remove codeql js ([20a3508](https://github.com/xavidop/genkit-azure-foundry-go/commit/20a3508496314da00cb2394ab4064d0cfcb1d307))

## 1.0.0 (2025-12-02)

### 🚀 Features

* plugin initial version ([374961e](https://github.com/xavidop/genkit-azure-foundry-go/commit/374961ed525697c23034d0ff8a2dd47f5201eb73))
