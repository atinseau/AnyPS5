#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/GpuModeEligibility.hpp"
#include "IntermediateRepresentation/IrMetadata/ResourcePlan.hpp"
#include "RdnaDecoder/RdnaInstructionDecoder.hpp"
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

using namespace ShaderRecompiler;
using namespace AgcDriver::DriverDetail;

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

IrResourcePlan Plan(IrShaderStage stage) {
    IrResourcePlan plan;
    plan.stage = stage;
    plan.srtPlanComplete = true;
    plan.resourceTrackingComplete = true;
    return plan;
}

IrResourcePlan Branching() {
    auto plan = Plan(IrShaderStage::Compute);
    plan.controlFlow.push_back(ResourceBlock{});
    plan.valueStorage.Reserve(1);
    ResourceBlock branch;
    branch.condition = plan.valueStorage.Create(IrOpcode::Void, IrType::Bool, 0u);
    plan.controlFlow.push_back(branch);
    return plan;
}

ImageResource Image(ImageResourceClass resourceClass, std::uint32_t table) {
    ImageResource image;
    image.resourceClass = resourceClass;
    image.dimension = RdnaImageDimension::Dim2D;
    image.table = table;
    return image;
}

DescriptorSource Column(std::uint32_t heapSource) {
    TableColumn column;
    column.heapSource = heapSource;
    DescriptorSource source;
    source.tableColumn = column;
    return source;
}

struct Case {
    const char* name;
    void (*build)(IrResourcePlan&);
    std::uint32_t expected;
};

void Classes() {
    const Case cases[] = {
        {"an empty compute plan", [](IrResourcePlan&) {}, 0u},
        {"a sampled image read from a table", [](IrResourcePlan& plan) { plan.info.images.push_back(Image(ImageResourceClass::Sampled, 0u)); }, 0u},
        {"a direct sampled image", [](IrResourcePlan& plan) { plan.info.images.push_back(Image(ImageResourceClass::Sampled, NoTable)); }, GpuModeDirectImage},
        {"a storage image", [](IrResourcePlan& plan) { plan.info.images.push_back(Image(ImageResourceClass::Storage, NoTable)); }, GpuModeStorageImage},
        {"an image atomic", [](IrResourcePlan& plan) {
            auto image = Image(ImageResourceClass::Storage, NoTable);
            image.atomic = true;
            plan.info.images.push_back(image);
        }, GpuModeStorageImage | GpuModeImageAtomic},
        {"a multisampled image in a table", [](IrResourcePlan& plan) {
            auto image = Image(ImageResourceClass::Sampled, 0u);
            image.dimension = RdnaImageDimension::Dim2DMsaaArray;
            plan.info.images.push_back(image);
        }, GpuModeMultisample},
        {"a nested image table", [](IrResourcePlan& plan) {
            auto image = Image(ImageResourceClass::Sampled, 0u);
            image.nestedTable = true;
            plan.info.images.push_back(image);
        }, GpuModeNestedTable},
        {"a nested sampler table", [](IrResourcePlan& plan) {
            SamplerResource sampler;
            sampler.nestedTable = true;
            plan.info.samplers.push_back(sampler);
        }, GpuModeNestedTable},
        {"a table column over a plain source", [](IrResourcePlan& plan) {
            plan.descriptorSources.push_back(DescriptorSource{});
            plan.descriptorSources.push_back(Column(0u));
        }, 0u},
        {"a table column over a table column", [](IrResourcePlan& plan) {
            plan.descriptorSources.push_back(DescriptorSource{});
            plan.descriptorSources.push_back(Column(0u));
            plan.descriptorSources.push_back(Column(1u));
        }, GpuModeNestedTable},
        {"a packed sampled image", [](IrResourcePlan& plan) {
            auto image = Image(ImageResourceClass::Sampled, 0u);
            image.packed = true;
            plan.info.images.push_back(image);
        }, GpuModeImageShape},
        {"a sampled image read by elements", [](IrResourcePlan& plan) {
            auto image = Image(ImageResourceClass::Sampled, 0u);
            image.byElements = 2u;
            plan.info.images.push_back(image);
        }, GpuModeImageShape},
        {"a table operation the bindless heap refuses", [](IrResourcePlan& plan) {
            auto image = Image(ImageResourceClass::Sampled, 0u);
            image.tableOperation = TableOperation::Unsupported;
            plan.info.images.push_back(image);
        }, GpuModeImageShape},
        {"a buffer over an image", [](IrResourcePlan& plan) {
            BufferResource buffer;
            buffer.imageAlias = 0u;
            plan.info.buffers.push_back(buffer);
        }, GpuModeBufferOverImage},
        {"a tessellation evaluation stage", [](IrResourcePlan& plan) { plan.stage = IrShaderStage::TessellationEvaluation; }, GpuModeStage},
        {"a fetch stage", [](IrResourcePlan& plan) { plan.stage = IrShaderStage::Fetch; }, GpuModeStage},
        {"an incomplete SRT plan", [](IrResourcePlan& plan) { plan.srtPlanComplete = false; }, GpuModeIncompletePlan},
        {"untracked resources", [](IrResourcePlan& plan) { plan.resourceTrackingComplete = false; }, GpuModeIncompletePlan},
        {"a uniform fill", [](IrResourcePlan& plan) { plan.uniformFill.fill.kind = UniformFillKind::Buffer; }, GpuModeUniformFill},
        {"a vertex fetch", [](IrResourcePlan& plan) { plan.info.vertexFetchComponents[3] = 4u; }, GpuModeVertexFetch},
    };
    for (const auto& item : cases) {
        auto plan = Plan(IrShaderStage::Compute);
        item.build(plan);
        const auto mask = GpuModeClass(plan);
        Require(mask == item.expected, std::string(item.name) + " classed as " + GpuModeLabel(mask) + " instead of " + GpuModeLabel(item.expected));
    }
    for (const auto stage : {IrShaderStage::Vertex, IrShaderStage::Pixel, IrShaderStage::Mesh}) {
        Require(GpuModeClass(Plan(stage)) == 0u, "a vertex, pixel or mesh plan is refused for its stage");
    }
    SetGcnGuestShaders(true);
    const auto gcn = GpuModeClass(Plan(IrShaderStage::Compute));
    SetGcnGuestShaders(false);
    Require(gcn == GpuModeGcn, "a GCN plan is classed as " + GpuModeLabel(gcn));
}

void ConditionalReads() {
    auto plan = Plan(IrShaderStage::Compute);
    plan.controlFlow.push_back(ResourceBlock{});
    Require(!GpuModeConditionalReads(plan), "a plan without a branch condition reads conditionally");
    Require(GpuModeConditionalReads(Branching()), "a branch the CPU walk decides is not counted as a conditional read");
    auto compacted = Plan(IrShaderStage::Compute);
    compacted.controlFlow.push_back(ResourceBlock{});
    compacted.controlFlow.push_back(ResourceBlock{});
    compacted.compact.conditions = {CompactResourcePlan::NoValue, CompactResourcePlan::NoValue};
    Require(!GpuModeConditionalReads(compacted), "a compact plan without a branch condition reads conditionally");
    compacted.compact.conditions[1] = 0u;
    Require(GpuModeConditionalReads(compacted), "a branch kept only in the compact plan is not counted as a conditional read");
}

void Tally() {
    const auto plain = Plan(IrShaderStage::Compute);
    const auto branching = Branching();
    auto direct = Plan(IrShaderStage::Compute);
    direct.info.images.push_back(Image(ImageResourceClass::Sampled, NoTable));
    auto storage = Plan(IrShaderStage::Compute);
    storage.info.images.push_back(Image(ImageResourceClass::Storage, NoTable));

    GpuModeEvidence eligible;
    eligible.Note(&plain);
    GpuModeEvidence covered;
    covered.Note(&direct);
    GpuModeEvidence refused;
    refused.Note(&direct);
    refused.Note(&storage);
    GpuModeEvidence missing;
    missing.Note(nullptr);
    GpuModeEvidence conditional;
    conditional.Note(&branching);
    const GpuModeEvidence uncaptured;
    Require(eligible.Class() == 0u && !eligible.conditional, "a plain plan is not eligible");
    Require(refused.Class() == (GpuModeStorageImage | GpuModeDirectImage), "the stages of one packet do not add their classes up");
    Require(missing.Class() == GpuModeIncompletePlan, "a capture without a plan is not refused");
    Require(uncaptured.Class() == GpuModeNotCaptured, "a packet without a capture is not counted apart");
    Require(conditional.conditional, "a branching plan is not counted as reading conditionally");
    Require(GpuModeLabel(refused.Class()) == "storage image + direct T#", "unexpected label " + GpuModeLabel(refused.Class()));

    Require(GpuModeTally{}.Report() == "[gpu-mode] queue 0 packets by GPU-mode class (10 s; packets, capture ms, driver ms):", "an empty tally prints a packet type");
    GpuModeTally tally;
    tally.Add(GpuModeDispatchIndirect, eligible, 1.0, 4.0);
    tally.Add(GpuModeDispatchIndirect, covered, 1.0, 2.0);
    tally.Add(GpuModeDispatchIndirect, refused, 2.0, 2.0);
    tally.Add(GpuModeDispatchDirect, conditional, 0.5, 1.0);
    tally.Add(GpuModeDraw, uncaptured, 0.0, 1.0);
    const auto report = tally.Report();
    const auto has = [&](const std::string& text) { Require(report.find(text) != std::string::npos, "the report lacks \"" + text + "\": " + report); };
    has(" dispatch direct 1 0.5 1.0, eligible 100.0%/100.0% (100.0%/100.0% counting direct T# and vertex fetch) of capture/driver ms, conditional reads 1 0.5 1.0; by class: eligible 1 0.5 1.0;");
    has(" dispatch indirect 3 4.0 8.0, eligible 25.0%/50.0% (50.0%/75.0% counting direct T# and vertex fetch) of capture/driver ms, conditional reads 0 0.0 0.0; by class: eligible 1 1.0 4.0,");
    has(" direct T# 1 1.0 2.0");
    has(" storage image + direct T# 1 2.0 2.0");
    has(" draw 1 0.0 1.0, eligible 0.0%/0.0% (0.0%/0.0% counting direct T# and vertex fetch) of capture/driver ms, conditional reads 0 0.0 0.0; by class: not captured 1 0.0 1.0;");
}

}

int main() {
    try {
        Classes();
        ConditionalReads();
        Tally();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::puts("gpu-mode eligibility tests passed");
    return 0;
}
