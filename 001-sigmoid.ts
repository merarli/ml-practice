// 用語に合わせた型エイリアス
type FeatureVector = number[]; // FeatureVector: 入力1次元
type WeightVector = number[]; // 1ユニットぶんの重み
type WeightMatrix = number[][]; // [units × features]
type BiasVector = number[]; // 各ユニットのバイアス

// features: 入力ベクトル(特徴量)
// weights: 重みベクトル(重み)
// bias: バイアス(バイアス)
// logit: 線形結合の出力(ロジット)
// sigmoid: シグモイド関数の出力(0〜1の確率)
// unit: ユニット(ニューロン)
// layer: 層(ニューラルネットワークの層)
// dense: デンス(デンス)

/** 重み付き和（内積 / dot product） */
export const weightedSum = (
  featureVector: FeatureVector,
  weights: WeightVector
): number => {
  // 入力と重みの長さが一致しない場合はエラー
  if (featureVector.length !== weights.length) {
    throw new Error("length mismatch");
  }
  // 重み付き和を計算

  let sum = 0;

  featureVector.forEach((feature, index) => {
    sum += feature * weights[index];
  });

  return sum;
};

/** 線形結合（logit）: z = w·features + b */
export const linearCombination = (
  featureVector: FeatureVector,
  weights: WeightVector,
  bias = 0
): number => {
  return weightedSum(featureVector, weights) + bias;
};

/** 数値安定な Sigmoid（シグモイド） */
export const sigmoid = (logit: number): number => {
  return 0.5 * (1 + Math.tanh(0.5 * logit));
};

/** 1ユニット（1ニューロン）の順伝播：linear → sigmoid */
export const logisticUnit = (
  featureVector: FeatureVector,
  weights: WeightVector,
  bias = 0
): number => {
  return sigmoid(linearCombination(featureVector, weights, bias));
};

/** 1層（Dense〔デンス〕）の順伝播：複数ユニットを並列に計算 */
export const denseSigmoid = (
  featureVector: FeatureVector,
  weightMatrix: WeightMatrix,
  biasVector: BiasVector = []
): number[] => {
  return weightMatrix.map((weightVector, index) =>
    logisticUnit(featureVector, weightVector, biasVector[index] ?? 0)
  );
};

// --- 使い方例 ---
// 入力ベクトル（特徴量の配列）
const featureVector: FeatureVector = [0.2, -0.7, 1.5];
// 重みマトリクス（ユニットごとの重みの配列）
const weightMatrix: WeightMatrix = [
  [0.1, -0.3, 0.5], // unit 1
  [0.7, 0.2, -0.4], // unit 2
];
// バイアスベクトル（ユニットごとのバイアスの配列）
const biasVector: BiasVector = [0.0, 0.1];

// ユニット1の出力
console.log(
  "unit1:",
  logisticUnit(featureVector, weightMatrix[0], biasVector[0])
); // 0〜1
// 層の出力
console.log("layer:", denseSigmoid(featureVector, weightMatrix, biasVector)); // 例: [0.57..., 0.45...]
