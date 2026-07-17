#include "bridge.h"
#include "neuralnet/nninterface.h"
#include "neuralnet/nneval.h"

#include <memory>
#include <mutex>
#include "benty-graph-bridge.h"

// The bridge uses input buffers without constructing an upstream search engine.
NNResultBuf::NNResultBuf()
  : hasResult(false),
    includeOwnerMap(false),
    boardXSizeForServer(0),
    boardYSizeForServer(0),
    hasRowMeta(false),
    errorLogLockout(false),
    symmetry(0),
    policyOptimism(0)
{}

NNResultBuf::~NNResultBuf() = default;

namespace {
thread_local std::string error;

struct Handle {
  ComputeContext* context = nullptr;
  ComputeHandle* compute = nullptr;
  InputBuffers* buffers = nullptr;
  int x;
  int y;
  float outputScale;
  bool canPack;
  bool graphAttention;
  LoadedModel* model;
  int maxBatch;
  bool fp16;
  int device;
  std::map<int,std::unique_ptr<Handle>> graphHandles;
  std::vector<std::unique_ptr<NNResultBuf>> rows;
  std::vector<std::unique_ptr<NNOutput>> results;
  std::vector<NNResultBuf*> inputs;
  std::vector<NNOutput*> outputs;

  static std::unique_ptr<Handle> create(
    LoadedModel* model, int x, int y, int batch, bool fp16, int device, NativeTensor::Packing packing
  );
  void evaluate(int n, const float* spatial, const float* global, float* output);

  ~Handle() {
    graphHandles.clear();
    if(buffers)
      NeuralNet::freeInputBuffers(buffers);
    if(compute)
      NeuralNet::freeComputeHandle(compute);
    if(context)
      NeuralNet::freeComputeContext(context);
  }
};
}

const char* kg_error() {
  return error.c_str();
}

void* kg_load(const char* path) {
  try {
    static std::once_flag initialized;
    std::call_once(initialized, NeuralNet::globalInitialize);
    return NeuralNet::loadModelFile(path, "");
  }
  catch(const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}

void kg_free_model(void* m) {
  NeuralNet::freeLoadedModel(static_cast<LoadedModel*>(m));
}

const char* kg_name(void* m) {
  return NeuralNet::getModelDesc(static_cast<LoadedModel*>(m)).name.c_str();
}

namespace {
std::unique_ptr<Handle> Handle::create(
  LoadedModel* model, int x, int y, int batch, bool fp16, int device, NativeTensor::Packing packing
) {
  auto h = std::make_unique<Handle>();
  h->x = x;
  h->y = y;
  h->model = model;
  h->maxBatch = batch;
  h->fp16 = fp16;
  h->device = device;
  const auto& desc = NeuralNet::getModelDesc(model);
  h->graphAttention = BentYGraph::hasAttention(desc.trunk.blocks);
  h->canPack = !h->graphAttention && x == y && desc.hasAnyTransformerBlocks();
  ConfigParser cfg;
  cfg.overrideKey("packY",h->canPack && packing == NativeTensor::Packing::Y ? "true" : "false");
#ifdef USE_METAL_BACKEND
  cfg.overrideKey("packYavalath",h->canPack && packing == NativeTensor::Packing::Yavalath ? "true" : "false");
#endif
  h->context = NeuralNet::createComputeContext(
    {device},nullptr,x,y,"",fp16 ? enabled_t::Auto : enabled_t::False,model,cfg
  );
  h->compute = NeuralNet::createComputeHandle(h->context,model,nullptr,batch,false,false,device,0);
  h->outputScale = desc.postProcessParams.outputScaleMultiplier;
  h->buffers = NeuralNet::createInputBuffers(model,batch,x,y);
  h->outputs.reserve(batch);
  for(int i = 0; i < batch; i++) {
    auto r = std::make_unique<NNResultBuf>();
    r->boardXSizeForServer = x;
    r->boardYSizeForServer = y;
    r->rowSpatialBuf.resize(NativeTensor::NUM_SPATIAL_FEATURES * x * y);
    r->rowGlobalBuf.resize(NativeTensor::NUM_GLOBAL_FEATURES);
    h->inputs.push_back(r.get());
    h->rows.push_back(std::move(r));
    auto o = std::make_unique<NNOutput>();
    o->nnXLen = x;
    o->nnYLen = y;
    h->results.push_back(std::move(o));
  }
  return h;
}
}

void* kg_create(void* model, int x, int y, int batch, bool fp16, int device, NativeTensor::Packing packing) {
  try {
    return Handle::create(static_cast<LoadedModel*>(model),x,y,batch,fp16,device,packing).release();
  }
  catch(const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}

void kg_free(void* handle) {
  delete static_cast<Handle*>(handle);
}

bool kg_fp16(void* handle) {
  return NeuralNet::isUsingFP16(static_cast<Handle*>(handle)->compute);
}

bool kg_can_pack(void* handle, NativeTensor::Packing packing) {
  const auto& h = *static_cast<Handle*>(handle);
  if(packing == NativeTensor::Packing::Y)
    return h.canPack;
#ifdef USE_METAL_BACKEND
  if(packing == NativeTensor::Packing::Yavalath)
    return h.canPack;
#endif
  return false;
}

namespace {
void Handle::evaluate(int n, const float* spatial, const float* global, float* output) {
  if(graphAttention && BentYGraph::evaluateMixed(*this,n,spatial,global,output))
    return;
  int area = x*y;
  int batch = n;
#ifdef USE_METAL_BACKEND
  // Reuse MPSGraph shapes with at most seven padding rows above batch eight.
  batch = n <= 8 ? 1 : ((n+7)/8)*8;
  while(batch < n)
    batch *= 2;
  batch = std::min(batch,static_cast<int>(rows.size()));
#endif
  outputs.resize(batch);
  for(int i = 0; i < batch; i++) {
    int source = std::min(i,n-1);
    std::copy_n(spatial + source * NativeTensor::NUM_SPATIAL_FEATURES * area,
      NativeTensor::NUM_SPATIAL_FEATURES * area,rows[i]->rowSpatialBuf.data());
    std::copy_n(global + source * NativeTensor::NUM_GLOBAL_FEATURES,
      NativeTensor::NUM_GLOBAL_FEATURES,rows[i]->rowGlobalBuf.data());
    outputs[i] = results[i].get();
  }
  NeuralNet::getOutput(compute,buffers,batch,inputs.data(),outputs);
  for(int i = 0; i < n; i++) {
    auto& o = *outputs[i];
    float* dst = output + i * (area + NativeTensor::NUM_EXTRA_OUTPUTS);
    std::copy_n(o.policyProbs,area+1,dst);
    dst[area + NativeTensor::WIN] = o.whiteWinProb;
    dst[area + NativeTensor::LOSS] = o.whiteLossProb;
    dst[area + NativeTensor::NO_RESULT] = o.whiteNoResultProb;
    dst[area + NativeTensor::VAR_TIME_LEFT] = o.varTimeLeft;
    dst[area + NativeTensor::SHORTTERM_WINLOSS_ERROR] = o.shorttermWinlossError;
    // Return logits in the model's output scale for the client's postprocessing.
    for(int j = 0; j < area + NativeTensor::NUM_EXTRA_OUTPUTS; j++)
      dst[j] *= outputScale;
  }
}
}

bool kg_evaluate(void* handle, int n, const float* spatial, const float* global, float* output) {
  try {
    static_cast<Handle*>(handle)->evaluate(n,spatial,global,output);
    return true;
  }
  catch(const std::exception& e) {
    error = e.what();
    return false;
  }
}
