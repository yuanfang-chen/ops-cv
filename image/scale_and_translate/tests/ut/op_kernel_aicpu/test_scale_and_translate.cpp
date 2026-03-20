#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "aicpu_read_file.h"
#include "aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Core"
#include <random>

using namespace std;
using namespace aicpu;

class TEST_SCALEANDTRANSLATE_UT : public testing::Test {};

template<typename T>
void SetCheckerboardImageInput(int64_t batch_size, int64_t num_row_squares,
                               int64_t num_col_squares, int64_t square_size,
                               int64_t num_channels, std::vector<T>& data) {
  const int64_t row_size = num_col_squares * square_size * num_channels;
  const int64_t image_size = num_row_squares * square_size * row_size;
  data.resize(batch_size * image_size);
  typedef std::mt19937 RNG_Engine;
  RNG_Engine rng;
  rng.seed(0);
  std::uniform_real_distribution<float> Unifrom_01(0, 1);
  std::vector<float> col(num_channels);
  for (int b = 0; b < batch_size; ++b) {
    for (int y = 0; y < num_row_squares; ++y) {
      for (int x = 0; x < num_col_squares; ++x) {
        for (int n = 0; n < num_channels; ++n) {
          col[n] = Unifrom_01(rng);
        }
        for (int r = y * square_size; r < (y + 1) * square_size; ++r) {
          auto it = data.begin() + b * image_size + r * row_size +
                    x * square_size * num_channels;
          for (int n = 0; n < square_size; ++n) {
            for (int chan = 0; chan < num_channels; ++chan, ++it) {
              *it = static_cast<T>(col[chan] * 255.0f);
            }
          }
        }
      }
    }
  }
}

#define CREATE_NODEDEF(shapes, data_types, datas, kernel_type_str, antialias) \
  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();            \
  NodeDefBuilder(node_def.get(), "ScaleAndTranslate", "ScaleAndTranslate")    \
      .Input({"images", (data_types)[0], (shapes)[0], (datas)[0]})            \
      .Input({"size", (data_types)[1], (shapes)[1], (datas)[1]})              \
      .Input({"scale", (data_types)[2], (shapes)[2], (datas)[2]})             \
      .Input({"translation", (data_types)[3], (shapes)[3], (datas)[3]})       \
      .Output({"y", (data_types)[4], (shapes)[4], (datas)[4]})                \
      .Attr("kernel_type", (kernel_type_str))                                 \
      .Attr("antialias", (antialias));

template <typename T1>
void RunScaleAndTranslateKernel(vector<string> data_files, vector<DataType> data_types,
                                vector<vector<int64_t>>& shapes, std::string kernel_type_str, bool antialias) {
  string data_path = ktestcaseFilePath + data_files[0];
  uint64_t image_size = CalTotalElements(shapes, 0);
  T1* image = new T1[image_size];
  bool status = ReadFile(data_path, image, image_size);
  EXPECT_EQ(status, true);

  data_path = ktestcaseFilePath + data_files[1];
  uint64_t size = CalTotalElements(shapes, 1);
  int32_t* size_data = new int32_t[size];
  status = ReadFile(data_path, size_data, size);
  EXPECT_EQ(status, true);

  data_path = ktestcaseFilePath + data_files[2];
  uint64_t scale_size = CalTotalElements(shapes, 2);
  float* scale_data = new float[scale_size];
  status = ReadFile(data_path, scale_data, scale_size);
  EXPECT_EQ(status, true);

  data_path = ktestcaseFilePath + data_files[3];
  uint64_t translate_size = CalTotalElements(shapes, 3);
  float* translate_data = new float[translate_size];
  status = ReadFile(data_path, translate_data, translate_size);
  EXPECT_EQ(status, true);

  uint64_t output_size = CalTotalElements(shapes, 4);
  float* output = new float[output_size];

  vector<void*> datas = {(void*)image, (void*)size_data, (void*)scale_data, (void*)translate_data, (void*)output};

  CREATE_NODEDEF(shapes, data_types, datas, kernel_type_str, antialias);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);

  data_path = ktestcaseFilePath + data_files[4];
  float* output_exp = new float[output_size];
  status = ReadFile(data_path, output_exp, output_size);
  EXPECT_EQ(status, true);

  bool compare = CompareResult(output, output_exp, output_size);
  EXPECT_EQ(compare, true);
  delete[] image;
  delete[] size_data;
  delete[] scale_data;
  delete[] translate_data;
  delete[] output;
  delete[] output_exp;
}

TEST_F(TEST_SCALEANDTRANSLATE_UT, LANCZOS3_KERNEL_FLOAT) {
  vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<int64_t> in_shape ={1, 2, 3, 1};
  vector<int64_t> out_shape ={1, 4, 6, 1};
  std::string num = "float_lanczos3";
  vector<vector<int64_t>> shapes = {in_shape, {2}, {2}, {2}, out_shape};
  vector<string> files{"scale_and_translate/data/scale_and_translate_data_image_" +num +".txt",
                       "scale_and_translate/data/scale_and_translate_data_size_" +num +".txt",
                       "scale_and_translate/data/scale_and_translate_data_scale_" +num +".txt",
                       "scale_and_translate/data/scale_and_translate_data_translate_" +num +".txt",
                       "scale_and_translate/data/scale_and_translate_data_output_" +num +".txt"};
  std::string kernel_type_str = "lanczos3";
  bool antialias = true;
  RunScaleAndTranslateKernel<float>(files, data_types, shapes, kernel_type_str, antialias);
}

TEST_F(TEST_SCALEANDTRANSLATE_UT, BOX_KERNEL_INT32) {
  vector<DataType> data_types = {DT_INT32, DT_INT32, DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<int64_t> in_shape ={1, 2, 3, 1};
  vector<int64_t> out_shape ={1, 4, 6, 1};
  std::string num = "int32_box";
  vector<vector<int64_t>> shapes = {in_shape, {2}, {2}, {2}, out_shape};
  vector<string> files{"scale_and_translate/data/scale_and_translate_data_image_" +num +".txt",
                       "scale_and_translate/data/scale_and_translate_data_size_" +num +".txt",
                       "scale_and_translate/data/scale_and_translate_data_scale_" +num +".txt",
                       "scale_and_translate/data/scale_and_translate_data_translate_" +num +".txt",
                       "scale_and_translate/data/scale_and_translate_data_output_" +num +".txt"};
  std::string kernel_type_str = "box";
  bool antialias = false;
  RunScaleAndTranslateKernel<int32_t>(files, data_types, shapes, kernel_type_str, antialias);
}
