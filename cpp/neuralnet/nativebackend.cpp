#include "../neuralnet/nninterface.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/modelversion.h"
#include "native/bridge.h"

#include <algorithm>
#include <array>
#include <memory>

using namespace std;
using NativeTensor::Packing;

struct LoadedModel {
  void* native;
};

struct ComputeContext {
  int x;
  int y;
  bool fp16;
  BoardShape boardShape;
};

struct ComputeHandle {
  ComputeContext* context;
  bool nhwc;
  void* model;
  int maxBatch;
  int device;
  Logger* logger;
  bool metal;
  Packing initialPacking;
  array<void*,3> handles{};

  void* create(Packing packing) {
    void* handle = kg_create(model,context->x,context->y,maxBatch,context->fp16,device,packing);
    if(!handle)
      throw StringError(kg_error());
    return handle;
  }

  ~ComputeHandle() {
    for(void* handle : handles) {
      if(handle)
        kg_free(handle);
    }
  }
};

struct InputBuffers {
  vector<float> spatial;
  vector<float> global;
  vector<float> output;
  vector<float> scratch;
};

void NeuralNet::globalInitialize() {}
void NeuralNet::globalCleanup() {}

void NeuralNet::printDevices() {
  cout << "Native " << kg_backend() << " inference" << endl;
}

LoadedModel* NeuralNet::loadModelFile(const string& file, const string&) {
  void* model = kg_load(file.c_str());
  if(!model)
    throw StringError(kg_error());
  return new LoadedModel{model};
}

void NeuralNet::freeLoadedModel(LoadedModel* m) {
  kg_free_model(m->native);
  delete m;
}

string NeuralNet::getModelName(const LoadedModel* m) {
  return kg_name(m->native);
}

int NeuralNet::getModelVersion(const LoadedModel*) {
  // The engine's input/postprocessing contract is independent of the native trunk descriptor.
  return NNModelVersion::defaultModelVersion;
}

Rules NeuralNet::getSupportedRules(const LoadedModel*, const Rules& desired, bool& supported) {
  supported = true;
  return desired;
}

ComputeContext* NeuralNet::createComputeContext(
  const vector<int>&,
  Logger*,
  int x,
  int y,
  const string&,
  const string&,
  bool,
  enabled_t fp16,
  enabled_t,
  const LoadedModel*,
  BoardShape boardShape
) {
  return new ComputeContext{x,y,fp16 != enabled_t::False,boardShape};
}

void NeuralNet::freeComputeContext(ComputeContext* c) {
  delete c;
}

static Packing packingForShape(BoardShape shape) {
  if(shape == BoardShape::Y)
    return Packing::Y;
  if(shape == BoardShape::Yavalath)
    return Packing::Yavalath;
  return Packing::Dense;
}

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* c,
  const LoadedModel* m,
  Logger* logger,
  int batch,
  bool,
  bool nhwc,
  int device,
  int
) {
  const string backend = kg_model_backend(m->native);
  const bool metal = backend == "Metal";
  const Packing preferred = metal ? packingForShape(c->boardShape) : Packing::Dense;
  auto h = unique_ptr<ComputeHandle>(new ComputeHandle{c,nhwc,m->native,batch,device,logger,metal,preferred});
  void*& initial = h->handles[static_cast<size_t>(preferred)];
  initial = h->create(preferred);
  if(preferred != Packing::Dense && !kg_can_pack(initial,preferred)) {
    std::swap(initial,h->handles[static_cast<size_t>(Packing::Dense)]);
    h->initialPacking = Packing::Dense;
  }
  if(logger) {
    logger->write("Native " + backend + ": " + kg_name(m->native));
    if(h->initialPacking != Packing::Dense)
      logger->write("Native " + backend + ": packed " + BoardShapeIO::toString(c->boardShape) + " transformer graph initialized");
  }
  return h.release();
}

void NeuralNet::freeComputeHandle(ComputeHandle* h) {
  delete h;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* h) {
  return kg_fp16(h->handles[static_cast<size_t>(h->initialPacking)]);
}

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel*, int batch, int x, int y) {
  return new InputBuffers{
    vector<float>(batch * NativeTensor::NUM_SPATIAL_FEATURES * x * y),
    vector<float>(batch * NativeTensor::NUM_GLOBAL_FEATURES),
    vector<float>(batch * (x*y + NativeTensor::NUM_EXTRA_OUTPUTS)),
    vector<float>(NativeTensor::NUM_SPATIAL_FEATURES * x * y)
  };
}

void NeuralNet::freeInputBuffers(InputBuffers* b) {
  delete b;
}

void NeuralNet::getOutput(
  ComputeHandle* h,
  InputBuffers* b,
  int n,
  NNResultBuf** inputs,
  vector<NNOutput*>& outputs
) {
  if(n == 0)
    return;
  int x = h->context->x;
  int y = h->context->y;
  int area = x*y;
  for(int i = 0; i < n; i++) {
    float* spatial = b->spatial.data() + i * NativeTensor::NUM_SPATIAL_FEATURES * area;
    SymmetryHelpers::copyInputsWithSymmetry(
      inputs[i]->rowSpatial,h->nhwc ? b->scratch.data() : spatial,
      1,y,x,NativeTensor::NUM_SPATIAL_FEATURES,h->nhwc,inputs[i]->symmetry,
      inputs[i]->boardShapeForServer,inputs[i]->boardXSizeForServer,inputs[i]->boardYSizeForServer
    );
    if(h->nhwc) {
      for(int c = 0; c < NativeTensor::NUM_SPATIAL_FEATURES; c++) {
        for(int j = 0; j < area; j++)
          spatial[c*area+j] = b->scratch[j*NativeTensor::NUM_SPATIAL_FEATURES+c];
      }
    }
    copy_n(inputs[i]->rowGlobal,NativeTensor::NUM_GLOBAL_FEATURES,
      b->global.data() + i * NativeTensor::NUM_GLOBAL_FEATURES);
  }
  const auto shape = inputs[0]->boardShapeForServer;
  Packing packing = (h->metal || (shape == BoardShape::Y && n >= 16)) ? packingForShape(shape) : Packing::Dense;
  if(packing != Packing::Dense &&
     (!kg_can_pack(h->handles[static_cast<size_t>(h->initialPacking)],packing) ||
       !std::all_of(inputs,inputs+n,[shape](const auto* row) { return row->boardShapeForServer == shape; })))
    packing = Packing::Dense;
  void*& inference = h->handles[static_cast<size_t>(packing)];
  if(!inference) {
    inference = h->create(packing);
    if(h->logger && packing != Packing::Dense)
      h->logger->write("Native " + string(kg_model_backend(h->model)) + ": packed " +
        BoardShapeIO::toString(shape) + " transformer graph enabled at batch " + Global::intToString(n));
  }
  if(!kg_evaluate(inference,n,b->spatial.data(),b->global.data(),b->output.data()))
    throw StringError(kg_error());
  for(int i = 0; i < n; i++) {
    const float* row = b->output.data() + i * (area + NativeTensor::NUM_EXTRA_OUTPUTS);
    SymmetryHelpers::copyOutputsWithSymmetry(
      row,outputs[i]->policyProbs,1,y,x,inputs[i]->symmetry,
      inputs[i]->boardShapeForServer,inputs[i]->boardXSizeForServer,inputs[i]->boardYSizeForServer
    );
    outputs[i]->policyProbs[area] = row[area + NativeTensor::POLICY_PASS];
    outputs[i]->whiteWinProb = row[area + NativeTensor::WIN];
    outputs[i]->whiteLossProb = row[area + NativeTensor::LOSS];
    outputs[i]->whiteNoResultProb = row[area + NativeTensor::NO_RESULT];
    outputs[i]->varTimeLeft = row[area + NativeTensor::VAR_TIME_LEFT];
    outputs[i]->shorttermWinlossError = row[area + NativeTensor::SHORTTERM_WINLOSS_ERROR];
  }
}

bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc*, int, int, int, bool, bool, const vector<float>&, vector<float>&
) {
  return false;
}

bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc*, int, int, int, bool, bool, const vector<float>&, const vector<float>&, vector<float>&
) {
  return false;
}

bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc*, int, int, int, bool, bool, const vector<float>&, const vector<float>&, vector<float>&
) {
  return false;
}

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc*, int, int, int, bool, bool, const vector<float>&, const vector<float>&, vector<float>&
) {
  return false;
}
