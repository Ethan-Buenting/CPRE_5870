#include <chrono>
#include <iostream>
#include <sstream>
#include <vector>

#include "Config.h"
#include "Model.h"
#include "quant_val_loader.h"
#include "Types.h"
#include "Utils.h"
#include "layers/Convolutional.h"
#include "layers/Dense.h"
#include "layers/Flatten.h"
#include "layers/Layer.h"
#include "layers/MaxPooling.h"
#include "layers/Softmax.h"

#ifdef ZEDBOARD
#include <file_transfer/file_transfer.h>
#endif

namespace ML {

// Build our ML toy model
Model buildToyModel(const Path modelPath, QuantManifest* qm = nullptr) {
    Model model;
    logInfo("--- Building Toy Model ---");

    // You can pick how you want to implement your layers, both are allowed:

    // LayerParams conv1_inDataParam(sizeof(fp32), {64, 64, 3});
    // LayerParams conv1_outDataParam(sizeof(fp32), {60, 60, 32});
    // LayerParams conv1_weightParam(sizeof(fp32), {5, 5, 3, 32}, modelPath / "conv1_weights.bin");
    // LayerParams conv1_biasParam(sizeof(fp32), {32}, modelPath / "conv1_biases.bin");
    // auto conv1 = new ConvolutionalLayer(conv1_inDataParam, conv1_outDataParam, conv1_weightParam, conv1_biasParam);

    // --- Conv 1: L1 ---
    // Input shape: 64x64x3
    // Output shape: 60x60x32

    model.addLayer<ConvolutionalLayer>(
        LayerParams{VAR_SIZE, {64, 64, 3}},
        LayerParams{VAR_SIZE, {60, 60, 32}},
        LayerParams{VAR_SIZE, {32, 3, 5, 5}, modelPath / "conv2d_weights.bin"},
        LayerParams{sizeof(fp32), {32}, modelPath / "conv2d_bias.bin"}
    );

    if (qm) {
        float Sb = qm->layers[0].bias_scale();
        float Si = qm->layers[1].input_scale;
        int zi = qm->layers[1].zero_point;
        model.getLayer(model.getNumLayers()-1).setQuant(Sb, Si, (i8)zi);
    }

    // --- Conv 2: L2 ---
    // Input shape: 60x60x32
    // Output shape: 56x56x32

    model.addLayer<ConvolutionalLayer>(
        LayerParams{VAR_SIZE, {60, 60, 32}},
        LayerParams{VAR_SIZE, {56, 56, 32}},
        LayerParams{VAR_SIZE, {32, 32, 5, 5}, modelPath / "conv2d_1_weights.bin"},
        LayerParams{sizeof(fp32), {32}, modelPath / "conv2d_1_bias.bin"}
    );

    if (qm) {
        float Sb = qm->layers[1].bias_scale();
        float Si = qm->layers[2].input_scale;
        int zi = qm->layers[2].zero_point;
        model.getLayer(model.getNumLayers()-1).setQuant(Sb, Si, (i8)zi);
    }

    // --- MPL 1: L3 ---
    // Input shape: 56x56x32
    // Output shape: 28x28x32

    model.addLayer<MaxPoolingLayer>(
        LayerParams{VAR_SIZE, {56, 56, 32}},  // input
        LayerParams{VAR_SIZE, {28, 28, 32}}
    );


    // --- Conv 3: L4 ---
    // Input shape: 28x28x32
    // Output shape: 26x26x64

    model.addLayer<ConvolutionalLayer>(
        LayerParams{VAR_SIZE, {28, 28, 32}},
        LayerParams{VAR_SIZE, {26, 26, 64}},
        LayerParams{VAR_SIZE, {64, 32, 3, 3}, modelPath / "conv2d_2_weights.bin"},
        LayerParams{sizeof(fp32), {64}, modelPath / "conv2d_2_bias.bin"}
    );

    if (qm) {
        float Sb = qm->layers[2].bias_scale();
        float Si = qm->layers[3].input_scale;
        int zi = qm->layers[3].zero_point;
        model.getLayer(model.getNumLayers()-1).setQuant(Sb, Si, (i8)zi);
    }

    // --- Conv 4: L5 ---
    // Input shape: 26x26x64
    // Output shape: 24x24x64

    model.addLayer<ConvolutionalLayer>(
        LayerParams{VAR_SIZE, {26, 26, 64}},
        LayerParams{VAR_SIZE, {24, 24, 64}},
        LayerParams{VAR_SIZE, {64, 64, 3, 3}, modelPath / "conv2d_3_weights.bin"},
        LayerParams{sizeof(fp32), {64}, modelPath / "conv2d_3_bias.bin"}
    );

    if (qm) {
        float Sb = qm->layers[3].bias_scale();
        float Si = qm->layers[4].input_scale;
        int zi = qm->layers[4].zero_point;
        model.getLayer(model.getNumLayers()-1).setQuant(Sb, Si, (i8)zi);
    }

    // --- MPL 2: L6 ---
    // Input shape: 24x24x64
    // Output shape: 12x12x64

    model.addLayer<MaxPoolingLayer>(
        LayerParams{VAR_SIZE, {24, 24, 64}},
        LayerParams{VAR_SIZE, {12, 12, 64}}
    );

    // --- Conv 5: L7 ---
    // Input shape: 12x12x64
    // Output shape: 10x10x64

    model.addLayer<ConvolutionalLayer>(
        LayerParams{VAR_SIZE, {12, 12, 64}},
        LayerParams{VAR_SIZE, {10, 10, 64}},
        LayerParams{VAR_SIZE, {64, 64, 3, 3}, modelPath / "conv2d_4_weights.bin"},
        LayerParams{sizeof(fp32), {64}, modelPath / "conv2d_4_bias.bin"}
    );

    if (qm) {
        float Sb = qm->layers[4].bias_scale();
        float Si = qm->layers[5].input_scale;
        int zi = qm->layers[5].zero_point;
        model.getLayer(model.getNumLayers()-1).setQuant(Sb, Si, (i8)zi);
    }

    // --- Conv 6: L8 ---
    // Input shape: 10x10x64
    // Output shape: 8x8x128

    model.addLayer<ConvolutionalLayer>(
        LayerParams{VAR_SIZE, {10, 10, 64}},
        LayerParams{VAR_SIZE, {8, 8, 128}},
        LayerParams{VAR_SIZE, {128, 64, 3, 3}, modelPath / "conv2d_5_weights.bin"},
        LayerParams{sizeof(fp32), {128}, modelPath / "conv2d_5_bias.bin"}
    );

    if (qm) {
        float Sb = qm->layers[5].bias_scale();
        float Si = qm->layers[6].input_scale;
        int zi = qm->layers[6].zero_point;
        model.getLayer(model.getNumLayers()-1).setQuant(Sb, Si, (i8)zi);
    }

    // --- MPL 3: L9 ---
    // Input shape: 8x8x128
    // Output shape: 4x4x128

    model.addLayer<MaxPoolingLayer>(
        LayerParams{VAR_SIZE, {8, 8, 128}},  // input
        LayerParams{VAR_SIZE, {4, 4, 128}}
    );

    // --- Flatten 1: L10 ---
    // Input shape: 4x4x128
    // Output shape: 2048

    model.addLayer<FlattenLayer>(
        LayerParams{VAR_SIZE, {4, 4, 128}},  // input
        LayerParams{VAR_SIZE, {2048}}
    );

    // --- Dense 1: L11 ---
    // Input shape: 2048
    // Output shape: 256

    model.addLayer<DenseLayer>(
        LayerParams{VAR_SIZE, {2048}},
        LayerParams{VAR_SIZE, {256}},
        LayerParams{VAR_SIZE, {2048, 256}, modelPath / "dense_weights.bin"},
        LayerParams{sizeof(fp32), {256}, modelPath / "dense_bias.bin"},
        Activation::ReLU
    );

    if (qm) {
        float Sb = qm->layers[6].bias_scale();
        float Si = qm->layers[7].input_scale;
        int zi = qm->layers[7].zero_point;
        model.getLayer(model.getNumLayers()-1).setQuant(Sb, Si, (i8)zi);
    }

    // --- Dense 2: L12 ---
    // Input shape: 256
    // Output shape: 200

    model.addLayer<DenseLayer>(
        LayerParams{VAR_SIZE, {256}},
        LayerParams{sizeof(fp32), {200}},
        LayerParams{VAR_SIZE, {256, 200}, modelPath / "dense_1_weights.bin"},
        LayerParams{sizeof(fp32), {200}, modelPath / "dense_1_bias.bin"},
        Activation::None
    );

    if (qm) {
        float Sb = qm->layers[7].bias_scale();
        float Si = 1.0;
        int zi = 0;
        model.getLayer(model.getNumLayers()-1).setQuant(Sb, Si, (i8)zi);
    }


    // --- Softmax 1: L13 ---
    // Input shape: 200
    // Output shape: 200

    model.addLayer<SoftmaxLayer>(
        LayerParams{sizeof(fp32), {200}},  // input
        LayerParams{sizeof(fp32), {200}}
    );

    return model;
}

void runBasicTest(const Model& model, const Path& basePath) {
    logInfo("--- Running Basic Test ---");

    // Load an image
    LayerData img = {{sizeof(fp32), {64, 64, 3}, "./data/image_0.bin"}};
    img.loadData();

    // Compare images
    std::cout << "Comparing image 0 to itself (max error): " << img.compare<fp32>(img) << std::endl
              << "Comparing image 0 to itself (T/F within epsilon " << ML::Config::EPSILON << "): " << std::boolalpha
              << img.compareWithin<fp32>(img, ML::Config::EPSILON) << std::endl;

    // Test again with a modified copy
    std::cout << "\nChange a value by 0.1 and compare again" << std::endl;
    
    LayerData imgCopy = img;
    imgCopy.get<fp32>(0) += 0.1;

    // Compare images
    img.compareWithinPrint<fp32>(imgCopy);

    // Test again with a modified copy
    log("Change a value by 0.1 and compare again...");
    imgCopy.get<fp32>(0) += 0.1;

    // Compare Images
    img.compareWithinPrint<fp32>(imgCopy);
}

void runLayerTest(const std::size_t layerNum, const Model& model, const Path& basePath) {
    // Load an image
    logInfo(std::string("--- Running Layer Test ") + std::to_string(layerNum + 1) + "---");

    // Construct a LayerData object from a LayerParams one
    // LayerData img(model[layerNum].getInputParams(), test_image_files[layerNum].first);
    // dimVec inDims = {2048};
    Path path = basePath;
    if(layerNum == 0) {
        path = basePath / "image_0.bin";
    } else {
        path = basePath / "image_0_data" / ("layer_" + std::to_string(layerNum - 1) + "_output.bin");
    }
    LayerData img(model[layerNum].getInputParams(), path);
    img.loadData();

    Timer timer("Layer Inference");

    // Debug for lab 3
    logInfo(std::string("Make it starting inference"));

    // Run inference on the model
    timer.start();
    const LayerData& output = model.inferenceLayer(img, layerNum, INFERENCE_TYPE);
    timer.stop();
    
    // Compare the output
    // Construct a LayerData object from a LayerParams one
    LayerData expected(output.getParams(), basePath / "image_0_data" / ("layer_" + std::to_string(layerNum) + "_output.bin"));
    expected.loadData();

    std::cout << "Right before compareWithinPrint() function\n";

    #ifdef QUANTIZE
    output.compareWithinPrint<i8>(expected);
    #else
    output.compareWithinPrint<fp32>(expected);
    #endif
}

void runInferenceTest(const Model& model, const Path& basePath) {
    // Load an image
    logInfo("--- Running Inference Test ---");

    // Construct a LayerData object from a LayerParams one
    LayerData img(model[0].getInputParams(), basePath / "image_0.bin");

    std::cout << "Successfully opened the image\n";

    img.loadData();

    Timer timer("Full Inference");

    // Run inference on the model
    timer.start();
    for (int i=0; i<1; i++){
        std::cout << "Right before inference start\n";
        const LayerData& output = model.inference(img, INFERENCE_TYPE);
        
        std::cout << "After inference\n";
        // Compare the output
        // Construct a LayerData object from a LayerParams one
        LayerData expected(model.getOutputLayer().getOutputParams(), basePath / "image_0_data" / "layer_11_output.bin");
        std::cout << "Created expected layerData object\n";
        expected.loadData();
        std::cout << "loaded expected Data\n";
        output.compareWithinPrint<fp32>(expected);
    }
    timer.stop();
}

// Helper function to grab the labels from metadata.txt from lab 1 images for Inference
static std::vector<int> loadLabels(const Path& metaPath, int expectedCount = 1000) {
    std::vector<int> labels;
    labels.resize(expectedCount, -1);

    std::ifstream in(metaPath);
    if (!in) {
        throw std::runtime_error("Failed to open metadata: " + metaPath);
    }

    std::string line;
    // skip header
    if (!std::getline(in, line)) return labels;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        // tabs or spaces both fine
        for (char& c : line) if (c == '\t') c = ' ';
        std::stringstream ss(line);

        int idx, H, W, C, label;
        std::string dtype;
        if (!(ss >> idx >> H >> W >> C >> label >> dtype)) continue;
        if (0 <= idx && idx < expectedCount) labels[idx] = label;
    }
    return labels;
}

void runInferenceAccuracyTest(const Model& model, const Path& basePath) {
    logInfo("--- Running Accuracy Test ---");
    int results_correct = 0;
    float totalTime = 0.0;

    // Get labels from images
    Path meta = basePath / "metadata.txt";
    std::vector<int> labels = loadLabels(meta, 1000);

    // Run inference on 1000 images, if top 1 guess is correct, add 1 results_correct
    for (int i = 0; i < 1000; i++) {
        Path path = basePath / ("image_" + std::to_string(i) + ".bin"); 
        LayerData img(model[0].getInputParams(), path);
        img.loadData();
        Timer timer("Inference Time");
        timer.start();
        const LayerData& output = model.inference(img, INFERENCE_TYPE);
        timer.stop();
        totalTime += timer.getTime();
        fp32 best_guess = 0.0;
        int best_guess_idx = 0;

        // Iterate through to find best guess
        for(int j = 0; j < 200; j++) {
            if(((const fp32*)output.raw())[j] > best_guess) {
                best_guess = ((const fp32*)output.raw())[j];
                best_guess_idx = j;
            }
        }

        if (best_guess_idx == labels[i]) {
            logInfo("--- correct ---");
            results_correct += 1;

        }
    }

    std::cout << "Results correct: " + std::to_string(results_correct) + '\n';
    fp32 accuracy = static_cast<fp32>(results_correct) / 1000.0;
    std::cout << "Accuracy: " + std::to_string(accuracy) + '\n';
    std::cout << "Model Accuracy: " + std::to_string(accuracy * 100) + "%\n";
    std::cout << "Total time elapsed: " + std::to_string(totalTime) + '\n';
}

void runQuantVSNaive(const Model& model, const Path& basePath, QuantManifest quant) {
    logInfo("--- Running Quantized vs Naive ---");
    Path naive_path = basePath / ".." / "data_new";
    Model naive = buildToyModel(naive_path / "model");

    LayerData naive_img(naive[0].getInputParams(), naive_path / "image_0.bin");
    naive_img.loadData();
    const LayerData& output = naive.inferenceLayer(naive_img, 0, Layer::InfType::NAIVE);

    LayerData quant_img(model[0].getInputParams(), basePath / "image_0.bin");
    quant_img.loadData();
    const LayerData& quant_o = model.inferenceLayer(quant_img, 0, Layer::InfType::QUANTIZED);
}

void runTests() {
    // Base input data path (determined from current directory of where you are running the command)
    // Path basePath("data");  // May need to be altered for zedboards loading from SD Cards
    #ifdef QUANTIZE
    Path basePath("data_q"); // Used to upload precomputed quantized values
    #else 
    Path basePath("data_new");
    #endif

    // Build the model and allocate the buffers
    Model model;
    #ifdef QUANTIZE
    try {
        QuantManifest manifest = load_manifest("data_q/model/manifest.json");
        model = buildToyModel(basePath / "model", &manifest);
    } catch (const std::exception& e) {
        std::cerr << "Error loading manifest: " << e.what() << std::endl;
    }
    #else
    model = buildToyModel(basePath / "model");
    #endif
    model.allocLayers();

    // Run some framework tests as an example of loading data
    // runBasicTest(model, basePath);

    // Run a layer inference test
    for(int i = 0; i < 11; i++) {
        runLayerTest(i, model, basePath);
    }

    // Run an end-to-end inference test
    runInferenceTest(model, basePath);

    // Run inference accuracy test with 1000 images from lab 1
    runInferenceAccuracyTest(model, "../../lab1/img_data_lab4");

    // Clean up
    model.freeLayers();
    std::cout << "\n\n----- ML::runTests() COMPLETE -----\n";
}

} // namespace ML

#ifdef ZEDBOARD
extern "C"
int main() {
    try {
        static FATFS fatfs;
        if (f_mount(&fatfs, "/", 1) != FR_OK) {
            throw std::runtime_error("Failed to mount SD card. Is it plugged in?");
        }
        ML::runTests();
    } catch (const std::exception& e) {
        std::cerr << "\n\n----- EXCEPTION THROWN -----\n" << e.what() << '\n';
    }
    std::cout << "\n\n----- STARTING FILE TRANSFER SERVER -----\n";
    FileServer::start_file_transfer_server();
}
#else
int main() {
    ML::runTests();
}
#endif