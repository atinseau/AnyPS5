#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/GpuModeEligibility.hpp"
#include "IntermediateRepresentation/IrMetadata/ResourcePlan.hpp"
#include "RdnaDecoder/RdnaInstructionDecoder.hpp"
#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>

namespace AgcDriver::DriverDetail {

namespace {

bool gpuModeStage(ShaderRecompiler::IrShaderStage stage) {
    return stage == ShaderRecompiler::IrShaderStage::Compute || stage == ShaderRecompiler::IrShaderStage::Vertex || stage == ShaderRecompiler::IrShaderStage::Pixel || stage == ShaderRecompiler::IrShaderStage::Mesh;
}

std::uint32_t imageClass(const ShaderRecompiler::ImageResource& image) {
    std::uint32_t mask = 0;
    if (image.resourceClass == ShaderRecompiler::ImageResourceClass::Storage) mask |= GpuModeStorageImage;
    if (image.atomic || image.atomic64) mask |= GpuModeImageAtomic;
    if (image.dimension == ShaderRecompiler::RdnaImageDimension::Dim2DMsaa || image.dimension == ShaderRecompiler::RdnaImageDimension::Dim2DMsaaArray) mask |= GpuModeMultisample;
    if (image.nestedTable) mask |= GpuModeNestedTable;
    if (image.resourceClass != ShaderRecompiler::ImageResourceClass::Sampled) return mask;
    if (image.packed || image.byElements != 0u || image.tableOperation != ShaderRecompiler::TableOperation::Supported) mask |= GpuModeImageShape;
    if (image.table == ShaderRecompiler::NoTable) mask |= GpuModeDirectImage;
    return mask;
}

bool nestedColumn(const ShaderRecompiler::IrResourcePlan& plan, const ShaderRecompiler::DescriptorSource& source) {
    if (!source.tableColumn.has_value()) return false;
    const auto heap = source.tableColumn->heapSource;
    return heap >= plan.descriptorSources.size() || plan.descriptorSources[heap].tableColumn.has_value();
}

}

std::uint32_t GpuModeClass(const ShaderRecompiler::IrResourcePlan& plan) {
    std::uint32_t mask = 0;
    for (const auto& image : plan.info.images) mask |= imageClass(image);
    if (std::ranges::any_of(plan.info.samplers, [](const ShaderRecompiler::SamplerResource& sampler) { return sampler.nestedTable; })) mask |= GpuModeNestedTable;
    if (std::ranges::any_of(plan.descriptorSources, [&](const ShaderRecompiler::DescriptorSource& source) { return nestedColumn(plan, source); })) mask |= GpuModeNestedTable;
    if (std::ranges::any_of(plan.info.buffers, [](const ShaderRecompiler::BufferResource& buffer) { return buffer.imageAlias != ShaderRecompiler::BufferResource::NoImageAlias; })) mask |= GpuModeBufferOverImage;
    if (!gpuModeStage(plan.stage)) mask |= GpuModeStage;
    if (!plan.srtPlanComplete || !plan.resourceTrackingComplete) mask |= GpuModeIncompletePlan;
    if (plan.uniformFill.fill.kind != ShaderRecompiler::UniformFillKind::None) mask |= GpuModeUniformFill;
    if (ShaderRecompiler::GcnGuestShaders()) mask |= GpuModeGcn;
    if (std::ranges::any_of(plan.info.vertexFetchComponents, [](std::uint8_t components) { return components != 0u; })) mask |= GpuModeVertexFetch;
    return mask;
}

bool GpuModeConditionalReads(const ShaderRecompiler::IrResourcePlan& plan) {
    return std::ranges::any_of(plan.controlFlow, [](const ShaderRecompiler::ResourceBlock& block) { return block.condition != nullptr; }) || std::ranges::any_of(plan.compact.conditions, [](std::uint32_t condition) { return condition != ShaderRecompiler::CompactResourcePlan::NoValue; });
}

std::string GpuModeLabel(std::uint32_t mask) {
    if (mask == 0u) return "eligible";
    std::string label;
    for (std::size_t bit = 0; bit < GpuModeBitCount; ++bit) {
        if ((mask & (1u << bit)) == 0u) continue;
        if (!label.empty()) label += " + ";
        label += GpuModeBitNames[bit];
    }
    return label;
}

void GpuModeEvidence::Note(const ShaderRecompiler::IrResourcePlan* plan) {
    captured = true;
    if (plan == nullptr) {
        mask |= GpuModeIncompletePlan;
        return;
    }
    mask |= GpuModeClass(*plan);
    conditional = conditional || GpuModeConditionalReads(*plan);
}

void GpuModeTally::Add(GpuModePacket packet, const GpuModeEvidence& evidence, double captureMs, double driverMs) {
    const GpuModeRow row{1, captureMs, driverMs};
    classes[packet][evidence.Class()].Add(row);
    if (evidence.conditional) conditional[packet].Add(row);
}

std::string GpuModeTally::Report() const {
    const auto share = [](double part, double whole) { return whole > 0 ? part * 100 / whole : 0.0; };
    std::string report = "[gpu-mode] queue 0 packets by GPU-mode class (10 s; packets, capture ms, driver ms):";
    char text[512];
    for (std::size_t packet = 0; packet < GpuModePacketCount; ++packet) {
        GpuModeRow total;
        GpuModeRow eligible;
        GpuModeRow covered;
        for (const auto& [mask, row] : classes[packet]) {
            total.Add(row);
            if (mask == 0u) eligible.Add(row);
            if ((mask & (GpuModeRefusals | GpuModeNotCaptured)) == 0u) covered.Add(row);
        }
        if (total.packets == 0) continue;
        const auto& branching = conditional[packet];
        std::snprintf(text, sizeof(text), " %s %llu %.1f %.1f, eligible %.1f%%/%.1f%% (%.1f%%/%.1f%% counting direct T# and vertex fetch) of capture/driver ms, conditional reads %llu %.1f %.1f; by class:", GpuModePacketNames[packet], static_cast<unsigned long long>(total.packets), total.captureMs, total.driverMs, share(eligible.captureMs, total.captureMs), share(eligible.driverMs, total.driverMs), share(covered.captureMs, total.captureMs), share(covered.driverMs, total.driverMs), static_cast<unsigned long long>(branching.packets), branching.captureMs, branching.driverMs);
        report += text;
        std::vector<std::pair<std::uint32_t, GpuModeRow>> sorted(classes[packet].begin(), classes[packet].end());
        std::ranges::sort(sorted, [](const auto& left, const auto& right) { return left.second.driverMs > right.second.driverMs; });
        for (const auto& [mask, row] : sorted) {
            std::snprintf(text, sizeof(text), " %s %llu %.1f %.1f,", GpuModeLabel(mask).c_str(), static_cast<unsigned long long>(row.packets), row.captureMs, row.driverMs);
            report += text;
        }
        report.back() = ';';
    }
    return report;
}

}
