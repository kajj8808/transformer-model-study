# Transformer Study

## Study Goals (진행 목표)

본 학습용 레포지터리는 트랜스포머의 핵심 로직을 밑바닥부터 이해하고, 이를 시각적으로 확인하는 것을 목표로 합니다.

- [>] **원리 이해용 코드 작성**: `node` 환경에서 `tsx`를 활용하여 Self-Attention, Encoder/Decoder 등의 핵심 구조를 직접 구현
- [ ] **웹에서 동작 (Demo)**: 브라우저 환경에서 모델의 동작 과정을 테스트하고 확인할 수 있는 대화형 웹 데모 페이지 구축

## Directory Structure

```text
📦 transformer-model-study
 ┣ 📂 next-app    # 브라우저 테스트를 위한 웹 데모 프로젝트 (Next.js)
 ┣ 📂 node        # 트랜스포머 핵심 원리 구현 및 테스트 환경 (Node.js)
 ┣ 📜 .gitignore
 ┗ 📜 README.md
```

## Tech Stack

- **Core Logic**: Node.js, TypeScript (tsx)
- **Web Demo**: Next.js, React

## Getting Started

각 폴더의 목적에 맞게 아래의 방법으로 실행할 수 있습니다.

### 1. 원리 이해용 코드 실행 (`node`)

```bash
cd node
npm install
# tsx --watch src/app.ts
npm run dev
```

### 2. 웹 데모 실행 (`next-app`)

```bash

cd next-app
npm install
npm run dev
```

## 기본 목표 이후 해볼 작업

- text를 넣으면 비슷한 그 텍스트와 비슷한 음악을 음악 리스트에서 가져와서 정보를 표시하거나, 재생가능하도록. 추천도 ok
