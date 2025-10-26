// Copyright (c) 2019 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "Pipeline.h"
#include <algorithm> // 新增：用于 NMS 排序

// 新增：计算 IoU（交并比），用于 NMS
float Detector::CalculateIoU(const Object& a, const Object& b) {
    float x1 = std::max(a.x, b.x);
    float y1 = std::max(a.y, b.y);
    float x2 = std::min(a.x + a.w, b.x + b.w);
    float y2 = std::min(a.y + a.h, b.y + b.h);
    float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float areaA = a.w * a.h;
    float areaB = b.w * b.h;
    return intersection / (areaA + areaB - intersection);
}

// 新增：NMS 非极大值抑制（过滤重叠框）
void Detector::NMS(std::vector<Object>& objects, float nmsThreshold) {
    // 按置信度降序排序
    std::sort(objects.begin(), objects.end(), [](const Object& a, const Object& b) {
        return a.prob > b.prob;
    });

    std::vector<bool> suppressed(objects.size(), false);
    for (size_t i = 0; i < objects.size(); ++i) {
        if (suppressed[i]) continue;
        for (size_t j = i + 1; j < objects.size(); ++j) {
            if (suppressed[j]) continue;
            float iou = CalculateIoU(objects[i], objects[j]);
            if (iou > nmsThreshold) {
                suppressed[j] = true;
            }
        }
    }

    // 保留未被抑制的框
    std::vector<Object> result;
    for (size_t i = 0; i < objects.size(); ++i) {
        if (!suppressed[i]) {
            result.push_back(objects[i]);
        }
    }
    objects = result;
}

//Detector::Detector(const std::string &modelDir, const std::string &labelPath,
//                   const int cpuThreadNum, const std::string &cpuPowerMode,
//                   int inputWidth, int inputHeight,
//                   const std::vector<float> &inputMean,
//                   const std::vector<float> &inputStd, float scoreThreshold)
//    : inputWidth_(inputWidth), inputHeight_(inputHeight), inputMean_(inputMean),
//      inputStd_(inputStd), scoreThreshold_(scoreThreshold) {
//  paddle::lite_api::MobileConfig config;
//  config.set_model_from_file(modelDir + "/model.nb");
//  config.set_threads(cpuThreadNum);
//  config.set_power_mode(ParsePowerMode(cpuPowerMode));
//  predictor_ =
//      paddle::lite_api::CreatePaddlePredictor<paddle::lite_api::MobileConfig>(
//          config);
//  labelList_ = LoadLabelList(labelPath);
//  colorMap_ = GenerateColorMap(labelList_.size());
//}

// 修改模型名字
Detector::Detector(const std::string &modelDir, const std::string &labelPath,
                   const int cpuThreadNum, const std::string &cpuPowerMode,
                   int inputWidth, int inputHeight,
                   const std::vector<float> &inputMean,
                   const std::vector<float> &inputStd, float scoreThreshold)
        : inputWidth_(inputWidth), inputHeight_(inputHeight), inputMean_(inputMean),
          inputStd_(inputStd), scoreThreshold_(scoreThreshold) {

    LOGD("Detector constructor start");
    LOGD("Model dir: %s", modelDir.c_str());
    LOGD("Label path: %s", labelPath.c_str());
    LOGD("CPU threads: %d, power mode: %s", cpuThreadNum, cpuPowerMode.c_str());
    LOGD("Input size: %dx%d", inputWidth, inputHeight);

    // 打印均值和标准差
    std::string meanStr, stdStr;
    for (float v : inputMean) meanStr += std::to_string(v) + ",";
    for (float v : inputStd) stdStr += std::to_string(v) + ",";
    LOGD("Input mean: %s", meanStr.c_str());
    LOGD("Input std: %s", stdStr.c_str());
    LOGD("Score threshold: %f", scoreThreshold);

    paddle::lite_api::MobileConfig config;
    std::string modelPath = modelDir + "/model.nb";// 修改模型名字
    LOGD("Loading model from: %s", modelPath.c_str()); // 新增日志
    if (!std::ifstream(modelPath)) {
        LOGD("Model file not found: %s", modelPath.c_str());
        // 处理错误（如抛出异常或返回）
    }
    config.set_model_from_file(modelPath);  // 新增：设置模型路径
    config.set_threads(cpuThreadNum);
    config.set_power_mode(ParsePowerMode(cpuPowerMode));
    LOGD("Creating PaddlePredictor...");
    predictor_ =
            paddle::lite_api::CreatePaddlePredictor<paddle::lite_api::MobileConfig>(
                    config);
    if (!predictor_) {
        LOGD("Failed to create PaddlePredictor!");
    } else {
        LOGD("PaddlePredictor created successfully");
    }

    labelList_ = LoadLabelList(labelPath);
    LOGD("Loaded %lu labels from %s", labelList_.size(), labelPath.c_str());
    colorMap_ = GenerateColorMap(labelList_.size());
    LOGD("Generated color map with %lu entries", colorMap_.size());
    LOGD("Detector constructor end");
}

std::vector<std::string> Detector::LoadLabelList(const std::string &labelPath) {
  std::ifstream file;
  std::vector<std::string> labels;
  file.open(labelPath);
  while (file) {
    std::string line;
    std::getline(file, line);
    labels.push_back(line);
  }
  file.clear();
  file.close();
  return labels;
}

std::vector<cv::Scalar> Detector::GenerateColorMap(int numOfClasses) {
  std::vector<cv::Scalar> colorMap = std::vector<cv::Scalar>(numOfClasses);
  for (int i = 0; i < numOfClasses; i++) {
    int j = 0;
    int label = i;
    int R = 0, G = 0, B = 0;
    while (label) {
      R |= (((label >> 0) & 1) << (7 - j));
      G |= (((label >> 1) & 1) << (7 - j));
      B |= (((label >> 2) & 1) << (7 - j));
      j++;
      label >>= 3;
    }
    colorMap[i] = cv::Scalar(R, G, B);
  }
  return colorMap;
}

void Detector::Preprocess(const cv::Mat &rgbaImage) {
  // Feed the input tensor with the data of the preprocessed image
  auto inputTensor = predictor_->GetInput(0);
  std::vector<int64_t> inputShape = {1, 3, inputHeight_, inputWidth_};
  inputTensor->Resize(inputShape);
  auto inputData = inputTensor->mutable_data<float>();
  cv::Mat resizedRGBAImage;
  cv::resize(rgbaImage, resizedRGBAImage,
             cv::Size(inputShape[3], inputShape[2]));
  cv::Mat resizedRGBImage;
  cv::cvtColor(resizedRGBAImage, resizedRGBImage, cv::COLOR_BGRA2RGB);
  resizedRGBImage.convertTo(resizedRGBImage, CV_32FC3, 1.0 / 255.0f);
  NHWC3ToNC3HW(reinterpret_cast<const float *>(resizedRGBImage.data), inputData,
               inputMean_.data(), inputStd_.data(), inputShape[3],
               inputShape[2]);
}

//void Detector::Postprocess(std::vector<Object> *results) {
//  auto outputTensor = predictor_->GetOutput(0);
//  auto outputData = outputTensor->data<float>();
//  auto outputShape = outputTensor->shape();
//  int outputSize = ShapeProduction(outputShape);
//  for (int i = 0; i < outputSize; i += 6) {
//    // Class id
//    auto class_id = static_cast<int>(round(outputData[i]));
//    // Confidence score
//    auto score = outputData[i + 1];
//    if (score < scoreThreshold_)
//      continue;
//    Object object;
//    object.class_name = class_id >= 0 && class_id < labelList_.size()
//                            ? labelList_[class_id]
//                            : "Unknow";
//    object.fill_color = class_id >= 0 && class_id < colorMap_.size()
//                            ? colorMap_[class_id]
//                            : cv::Scalar(0, 0, 0);
//    object.prob = score;
//    object.x = MIN(MAX(outputData[i + 2], 0.0f), 1.0f);
//    object.y = MIN(MAX(outputData[i + 3], 0.0f), 1.0f);
//    object.w = MIN(MAX(outputData[i + 4] - outputData[i + 2], 0.0f), 1.0f);
//    object.h = MIN(MAX(outputData[i + 5] - outputData[i + 3], 0.0f), 1.0f);
//    results->push_back(object);
//  }
//}

// 修改原有 Postprocess 函数，添加 NMS 调用
void Detector::Postprocess(std::vector<Object> *results) {
    auto outputTensor = predictor_->GetOutput(0);
    auto outputData = outputTensor->data<float>();
    auto outputShape = outputTensor->shape();
    int outputSize = ShapeProduction(outputShape);

    // 1. 解析原始输出（原有逻辑不变）
    for (int i = 0; i < outputSize; i += 6) {
        auto class_id = static_cast<int>(round(outputData[i]));
        auto score = outputData[i + 1];
        if (score < scoreThreshold_) continue;

        Object object;
        object.class_name = class_id >= 0 && class_id < labelList_.size() ? labelList_[class_id] : "Unknown";
        object.fill_color = class_id >= 0 && class_id < colorMap_.size() ? colorMap_[class_id] : cv::Scalar(0, 0, 0);
        object.prob = score;
        object.x = MIN(MAX(outputData[i + 2], 0.0f), 1.0f);
        object.y = MIN(MAX(outputData[i + 3], 0.0f), 1.0f);
        object.w = MIN(MAX(outputData[i + 4] - outputData[i + 2], 0.0f), 1.0f);
        object.h = MIN(MAX(outputData[i + 5] - outputData[i + 3], 0.0f), 1.0f);
        results->push_back(object);
    }

    // 2. 新增：执行 NMS（抑制重叠框，NMS 阈值设为 0.3，可调整）
    NMS(*results, 0.3f);
}

void Detector::Predict(const cv::Mat &rgbaImage, std::vector<Object> *results,
                       double *preprocessTime, double *predictTime,
                       double *postprocessTime) {
  auto t = GetCurrentTime();

  t = GetCurrentTime();
  Preprocess(rgbaImage);
  *preprocessTime = GetElapsedTime(t);
  LOGD("Detector postprocess costs %f ms", *preprocessTime);

  t = GetCurrentTime();
  predictor_->Run();
  *predictTime = GetElapsedTime(t);
  LOGD("Detector predict costs %f ms", *predictTime);

  t = GetCurrentTime();
  Postprocess(results);
  *postprocessTime = GetElapsedTime(t);
  LOGD("Detector postprocess costs %f ms", *postprocessTime);
}

Pipeline::Pipeline(const std::string &modelDir, const std::string &labelPath,
                   const int cpuThreadNum, const std::string &cpuPowerMode,
                   int inputWidth, int inputHeight,
                   const std::vector<float> &inputMean,
                   const std::vector<float> &inputStd, float scoreThreshold) {
  detector_.reset(new Detector(modelDir, labelPath, cpuThreadNum, cpuPowerMode,
                               inputWidth, inputHeight, inputMean, inputStd,
                               scoreThreshold));
}

void Pipeline::VisualizeResults(const std::vector<Object> &results,
                                cv::Mat *rgbaImage) {
  int oriw = rgbaImage->cols;
  int orih = rgbaImage->rows;
  for (int i = 0; i < results.size(); i++) {
    Object object = results[i];
    cv::Rect boundingBox = cv::Rect(object.x * oriw, object.y * orih,
                                    object.w * oriw, object.h * orih) &
                           cv::Rect(0, 0, oriw - 1, orih - 1);
    // Configure text size
    std::string text = object.class_name + ": ";
    std::string str_prob = std::to_string(object.prob);
    text += str_prob.substr(0, str_prob.find(".") + 4);
    int fontFace = cv::FONT_HERSHEY_PLAIN;
    double fontScale = 1.5f;
    float fontThickness = 1.0f;
    cv::Size textSize =
        cv::getTextSize(text, fontFace, fontScale, fontThickness, nullptr);
    // Draw roi object, text, and background
    cv::rectangle(*rgbaImage, boundingBox, object.fill_color, 2);
    cv::rectangle(*rgbaImage,
                  cv::Point2d(boundingBox.x,
                              boundingBox.y - round(textSize.height * 1.25f)),
                  cv::Point2d(boundingBox.x + boundingBox.width, boundingBox.y),
                  object.fill_color, -1);
    cv::putText(*rgbaImage, text, cv::Point2d(boundingBox.x, boundingBox.y),
                fontFace, fontScale, cv::Scalar(255, 255, 255), fontThickness);
  }
}

void Pipeline::VisualizeStatus(double preprocessTime, double predictTime,
                               double postprocessTime, cv::Mat *rgbaImage) {
  char text[255];
  cv::Scalar fontColor = cv::Scalar(255, 255, 255);
  int fontFace = cv::FONT_HERSHEY_PLAIN;
  double fontScale = 1.f;
  float fontThickness = 1;
  sprintf(text, "Preprocess time: %.1f ms", preprocessTime); // NOLINT
  cv::Size textSize =
      cv::getTextSize(text, fontFace, fontScale, fontThickness, nullptr);
  textSize.height *= 1.25f;
  cv::Point2d offset(10, textSize.height + 15);
  cv::putText(*rgbaImage, text, offset, fontFace, fontScale, fontColor,
              fontThickness);
  sprintf(text, "Predict time: %.1f ms", predictTime); // NOLINT
  offset.y += textSize.height;
  cv::putText(*rgbaImage, text, offset, fontFace, fontScale, fontColor,
              fontThickness);
  sprintf(text, "Postprocess time: %.3f ms", postprocessTime); // NOLINT
  offset.y += textSize.height;
  cv::putText(*rgbaImage, text, offset, fontFace, fontScale, fontColor,
              fontThickness);
}

bool Pipeline::Process(cv::Mat &rgbaImage, std::string savedImagePath) {
  double preprocessTime = 0, predictTime = 0, postprocessTime = 0;

  // Feed the image, run inference and parse the results
  std::vector<Object> results;
  detector_->Predict(rgbaImage, &results, &preprocessTime, &predictTime,
                     &postprocessTime);

  // Visualize the objects to the origin image
  VisualizeResults(results, &rgbaImage);

  // Visualize the status(performance data) to the origin image
  VisualizeStatus(preprocessTime, predictTime, postprocessTime, &rgbaImage);

  // Dump modified image if savedImagePath is set
  if (!savedImagePath.empty()) {
    cv::Mat bgrImage;
    cv::cvtColor(rgbaImage, bgrImage, cv::COLOR_RGBA2BGR);
    imwrite(savedImagePath, bgrImage);
  }

  return true;
}
