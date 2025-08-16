// 機械学習の基礎を学ぶ
// 足し算、引き算、掛け算の学習データを生成する

// 学習データ生成用の定数
const maxNumRange = 10; // 四則演算の最大値
const trainingDataCount = 1000;

// 演算子の定義
type Operator = "+" | "-" | "*";
const operators: Operator[] = ["+", "-", "*"];

const computeResult = (
  a: number,
  operatorPlus: 0 | 1,
  operatorMinus: 0 | 1,
  operatorMultiply: 0 | 1,
  b: number
): number => {
  if (operatorPlus === 1) {
    return a + b;
  } else if (operatorMinus === 1) {
    return a - b;
  } else if (operatorMultiply === 1) {
    return a * b;
  }

  return 0;
};

// 学習データの生成
const generateLearningMatrix = (maxNumRange: number) => {
  const learningMatrix: {
    a: number;
    b: number;
    operatorPlus: 0 | 1;
    operatorMinus: 0 | 1;
    operatorMultiply: 0 | 1;
    result: number;
    label: string;
  }[] = [];

  for (let i = 0; i < trainingDataCount; i++) {
    const a = Math.floor(Math.random() * maxNumRange);
    const b = Math.floor(Math.random() * maxNumRange);
    const operatorIndex = Math.floor(Math.random() * operators.length);
    let operatorPlus: 0 | 1 = 0;
    let operatorMinus: 0 | 1 = 0;
    let operatorMultiply: 0 | 1 = 0;

    if (operatorIndex === 0) {
      operatorPlus = 1;
    } else if (operatorIndex === 1) {
      operatorMinus = 1;
    } else if (operatorIndex === 2) {
      operatorMultiply = 1;
    }

    const result = computeResult(
      a,
      operatorPlus,
      operatorMinus,
      operatorMultiply,
      b
    );
    learningMatrix.push({
      a,
      b,
      operatorPlus,
      operatorMinus,
      operatorMultiply,
      result,
      label: `${a} ${operators[operatorIndex]} ${b} = ${result}`,
    });
  }
  return learningMatrix;
};

// 特徴量の長さ、中間層のユニット数、出力層のユニット数の定義
const featureVectorLength = 5;
const layer1Length = 16;
const outputLayerLength = 1;

// レイヤー1の重みとバイアス
let layer1WeightMatrix: number[][] = [];
let layer1BiasVector: number[] = [];

// 出力層の重みとバイアス
let outputWeightMatrix: number[][] = [];
let outputBiasVector: number[] = [];

// Xavier Uniformの重みの生成
// 入力: ファンイン(fanIn)、ファンアウト(fanOut)
// 出力: 重み(weight)
const xavierUniform = (
  inputUnitCount: number,
  outputUnitCount: number
): number => {
  let weight = 0;
  const limit = Math.sqrt(6 / (inputUnitCount + outputUnitCount));
  weight = (Math.random() * 2 - 1) * limit;
  return weight;
};

// 0~1の重みの生成
// 出力例: length=3の場合 [0.1, 0.2, 0.3]
const generateWeightVector = (
  length: number, // 重みベクトルの長さ
  inputUnitCount: number, // 入力層のユニット数
  outputUnitCount: number // 出力層のユニット数
): number[] => {
  if (length !== inputUnitCount) {
    throw new Error("重みベクトルの長さと入力層のユニット数が一致しません");
  }

  let weightVector: number[] = [];

  for (let i = 0; i < length; i++) {
    weightVector[i] = xavierUniform(inputUnitCount, outputUnitCount);
  }

  return weightVector;
};

// 0~1のバイアスの生成
// 入力: バイアスベクトルの長さ
// 出力: バイアスベクトル
// 出力例1: length=3の場合 [0, 0, 0]
// 出力例2: length=1の場合 [0]
const generateZeroBiasVector = (length: number): number[] => {
  return Array(length).fill(0);
};

const initializeWeightMatrixAndBias = (
  featureVectorLength: number,
  layer1Length: number,
  outputLayerLength: number
): void => {
  // レイヤー1の重みの生成
  for (let i = 0; i < layer1Length; i++) {
    layer1WeightMatrix[i] = generateWeightVector(
      featureVectorLength,
      featureVectorLength,
      layer1Length
    );
  }

  // レイヤー1のバイアスの生成
  layer1BiasVector = generateZeroBiasVector(layer1Length);

  // 出力層の重みの生成
  for (let i = 0; i < outputLayerLength; i++) {
    outputWeightMatrix[i] = generateWeightVector(
      layer1Length,
      layer1Length,
      outputLayerLength
    );
  }

  // 出力層のバイアスの生成
  outputBiasVector = generateZeroBiasVector(1);
};

const calcWeightedSumByTanh = (
  featureVector: number[],
  weightVector: number[],
  bias: number
) => {
  if (featureVector.length !== weightVector.length) {
    throw new Error("引数1(特徴量)と引数2(重み)の長さが一致しません");
  }

  let weightedSum = 0;

  featureVector.forEach((feature, index) => {
    weightedSum += feature * weightVector[index];
  });

  return Math.tanh(weightedSum + bias);
};

// 出力の計算
// 入力: 特徴量
// 出力: 出力層の出力
const calcOutput = (featureVector: number[]): number[] => {
  const layer1Output = layer1WeightMatrix.map((weightVector, index) =>
    calcWeightedSumByTanh(featureVector, weightVector, layer1BiasVector[index])
  );

  const outputOutput = outputWeightMatrix.map((weightVector, index) =>
    calcWeightedSumByTanh(layer1Output, weightVector, outputBiasVector[index])
  );

  return outputOutput;
};

// 学習データの生成
const learningMatrix = generateLearningMatrix(maxNumRange);

// 重みとバイアスの初期化
initializeWeightMatrixAndBias(
  featureVectorLength, // 特徴量の長さ
  layer1Length,
  outputLayerLength
);

console.log("初期のネットワークの重みとバイアス");
console.log("layer1WeightMatrix", layer1WeightMatrix);
console.log("layer1BiasVector", layer1BiasVector);
console.log("outputWeightMatrix", outputWeightMatrix);
console.log("outputBiasVector", outputBiasVector);

console.log("0番目の学習データを計算します");
console.log("learningMatrix[0]", learningMatrix[0]);

// とりあえず1個だけ
console.log(
  calcOutput([
    learningMatrix[0].a,
    learningMatrix[0].b,
    learningMatrix[0].operatorPlus,
    learningMatrix[0].operatorMinus,
    learningMatrix[0].operatorMultiply,
  ])
);
