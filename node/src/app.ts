import * as tf from "@tensorflow/tfjs";

// ============================================================================
// 1. 데이터 준비 (단어 사전 만들기)
// ============================================================================
// 학습할 아주 간단한 텍스트 데이터입니다.
const textData = "hello world";

// 고유한 글자(알파벳)만 뽑아서 사전을 만듭니다. (h, e, l, o, w, r, d, 공백)
const chars = Array.from(new Set(textData)).sort();
const vocabSize = chars.length;

// 글자를 숫자(Index)로, 숫자를 다시 글자로 바꾸는 맵
const charToIndex = new Map(chars.map((char, i) => [char, i]));
const indexToChar = new Map(chars.map((char, i) => [i, char]));

// ============================================================================
// 2. 모델 가중치 (Weights) 초기화
// ============================================================================
const hiddenSize = 8; // 단어의 의미를 담을 벡터의 크기

// 글자 인덱스를 벡터로 바꿔주는 임베딩 테이블 (vocabSize x hiddenSize)
const wEmbedding = tf.variable(tf.randomNormal([vocabSize, hiddenSize]));

// Self-Attention 가중치
const wQuery = tf.variable(tf.randomNormal([hiddenSize, hiddenSize]));
const wKey = tf.variable(tf.randomNormal([hiddenSize, hiddenSize]));
const wValue = tf.variable(tf.randomNormal([hiddenSize, hiddenSize]));

// 최종 출력을 다시 사전 크기(vocabSize)로 바꿔주는 가중치
const wOutput = tf.variable(tf.randomNormal([hiddenSize, vocabSize]));

// ============================================================================
// 3. 트랜스포머 전방향 패스 (Forward Pass)
// ============================================================================
function forwardModel(inputIndices: number[]) {
  return tf.tidy(() => {
    // 1. 임베딩: 입력된 숫자 배열을 벡터로 변환 (예: [0, 1] -> [[...], [...]])
    const inputTensor = tf.tensor1d(inputIndices, "int32");
    const embedded = tf.gather(wEmbedding, inputTensor);

    // 2. Self-Attention 연산 (Q, K, V 생성)
    const q = tf.matMul(embedded, wQuery);
    const k = tf.matMul(embedded, wKey);
    const v = tf.matMul(embedded, wValue);

    const matmulQK = tf.matMul(q, k, false, true);
    const dk = k.shape[k.shape.length - 1];
    let scaledScores = tf.div(matmulQK, tf.sqrt(tf.scalar(dk)));

    // [중요!] 미래 정보 가리기 (Causal Masking)
    // 2번째 글자를 예측할 때 3번째 글자 정보를 못 보게 상단 삼각형을 -Infinity로 덮습니다.
    const seqLen = inputIndices.length;
    const mask = tf.linalg.bandPart(tf.ones([seqLen, seqLen]), -1, 0); // 하단 삼각형만 1
    const negativeInfinity = tf.scalar(-1e9);
    scaledScores = tf.where(tf.equal(mask, 1), scaledScores, negativeInfinity);

    // 어텐션 가중치 및 최종 문맥 벡터 생성
    const attentionWeights = tf.softmax(scaledScores, -1);
    const contextVector = tf.matMul(attentionWeights, v);

    // 3. 최종 출력: 다시 단어 사전(vocabSize) 크기의 확률(Logits)로 변환
    const logits = tf.matMul(contextVector, wOutput);
    return logits;
  });
}

// ============================================================================
// 4. 학습 데이터 준비 (X -> Y)
// ============================================================================
// "hello world"에서
// X: "hello worl"
// Y: "ello world" (X보다 한 칸 미래의 정답)
const sequenceIndices = textData.split("").map((c) => charToIndex.get(c)!);
const trainX = sequenceIndices.slice(0, -1); // 처음부터 마지막 글자 전까지
const trainY = sequenceIndices.slice(1); // 두 번째 글자부터 끝까지

// 정답 데이터를 One-hot 벡터로 변환 (손실 계산용)
const targetYTensor = tf.oneHot(tf.tensor1d(trainY, "int32"), vocabSize);

// ============================================================================
// 5. 학습 루프 (Training)
// ============================================================================
const optimizer = tf.train.adamax(0.02);

console.log(
  `=== 'hello world' 자동완성 학습 시작 (총 글자 종류: ${vocabSize}개) ===\n`,
);

for (let epoch = 1; epoch <= 1000; epoch++) {
  tf.tidy(() => {
    optimizer.minimize(() => {
      const logits = forwardModel(trainX);

      // Categorical Crossentropy Loss (분류 문제의 표준 오차 함수)
      const loss = tf.losses.softmaxCrossEntropy(targetYTensor, logits);

      if (epoch % 50 === 0 || epoch === 1) {
        console.log(`Epoch ${epoch} | Loss: ${loss.dataSync()[0].toFixed(4)}`);
      }
      return loss as tf.Scalar;
    });
  });
}

// ============================================================================
// 6. 테스트: 진짜 자동 완성기 작동해보기
// ============================================================================
console.log("\n=== 🔮 자동 완성 테스트 ===");

function predictNextChar(inputText: string) {
  // 입력된 텍스트를 인덱스로 변환
  const indices = inputText.split("").map((c) => charToIndex.get(c)!);

  tf.tidy(() => {
    const logits = forwardModel(indices);
    // 마지막 글자의 예측 결과(마지막 행) 가져오기
    const lastTimeStepLogits = logits.slice([logits.shape[0] - 1, 0], [1, -1]);

    // 가장 확률이 높은 인덱스 찾기
    const predictedIndex = lastTimeStepLogits.argMax(-1).dataSync()[0];
    const predictedChar = indexToChar.get(predictedIndex);

    console.log(`입력: "${inputText}" -> 다음 글자 예측: "${predictedChar}"`);
  });
}

// 모델에게 시작 글자들을 주고 다음 글자를 예측하게 해봅니다.
predictNextChar("h");
predictNextChar("he");
predictNextChar("hel");
predictNextChar("hello w");
predictNextChar("hello wo");

predictNextChar("hello worol");
function generateFullText(seedText: string, generateLength: number) {
  let currentText = seedText;

  // 원하는 길이만큼 예측을 반복합니다.
  for (let i = 0; i < generateLength; i++) {
    const indices = currentText.split("").map((c) => {
      // 사전에 없는 글자가 들어오면 임의로 공백 처리 (에러 방지)
      return charToIndex.has(c) ? charToIndex.get(c)! : charToIndex.get(" ")!;
    });

    tf.tidy(() => {
      const logits = forwardModel(indices);
      const lastTimeStepLogits = logits.slice(
        [logits.shape[0] - 1, 0],
        [1, -1],
      );
      const predictedIndex = lastTimeStepLogits.argMax(-1).dataSync()[0];
      const predictedChar = indexToChar.get(predictedIndex);

      // 자기가 예측한 글자를 현재 텍스트 맨 뒤에 이어붙입니다!
      currentText += predictedChar;
    });
  }

  console.log(
    `\n✨ 자동 생성 결과 (시작 힌트: "${seedText}", 생성 길이: ${generateLength})`,
  );
  console.log(` ➔ "${currentText}"`);
}

generateFullText("h", 10); // 'h'만 주고 10글자를 스스로 쓰게 해봅니다.
generateFullText("hello", 6); // 'hello'를 주고 6글자를 스스로 쓰게 해봅니다.
