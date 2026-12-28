/* Enumerate the cooperative-matrix support of visible Vulkan devices.
 *
 * Citri's WMMA kernels assume the RDNA3 fragment layout (gfx11). RDNA4 lays
 * fragments differently, and the shapes RADV exposes for gfx1201 are only
 * known by asking. This tool is the source of those facts for
 * rdna4-port-analysis.md: device name, subgroup knobs, storage limits and the
 * full (M, N, K, A/B/C/Result type) list from
 * vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR.
 *
 * Build: cc -O2 -Wall diagnostics/coopmat-info.c -o build/coopmat-info -lvulkan
 * Run:   build/coopmat-info [device-index]
 */
#include <vulkan/vulkan.h>

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "%s -> %d\n", #x, r_); exit(1); } } while (0)

static const char *component(VkComponentTypeKHR t) {
    switch (t) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
    case VK_COMPONENT_TYPE_SINT8_KHR: return "s8";
    case VK_COMPONENT_TYPE_SINT16_KHR: return "s16";
    case VK_COMPONENT_TYPE_SINT32_KHR: return "s32";
    case VK_COMPONENT_TYPE_SINT64_KHR: return "s64";
    case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
    case VK_COMPONENT_TYPE_UINT16_KHR: return "u16";
    case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
    case VK_COMPONENT_TYPE_UINT64_KHR: return "u64";
    case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16";
    case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return "e4m3";
    case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return "e5m2";
    default: return "other";
    }
}

static void stages(VkShaderStageFlags f, char *out, size_t n) {
    static const struct { VkShaderStageFlagBits bit; const char *name; } table[] = {
        {VK_SHADER_STAGE_VERTEX_BIT, "vertex"}, {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, "tess_ctrl"},
        {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, "tess_eval"}, {VK_SHADER_STAGE_GEOMETRY_BIT, "geometry"},
        {VK_SHADER_STAGE_FRAGMENT_BIT, "fragment"}, {VK_SHADER_STAGE_COMPUTE_BIT, "compute"},
        {VK_SHADER_STAGE_TASK_BIT_EXT, "task"}, {VK_SHADER_STAGE_MESH_BIT_EXT, "mesh"},
        {VK_SHADER_STAGE_RAYGEN_BIT_KHR, "raygen"}, {VK_SHADER_STAGE_ANY_HIT_BIT_KHR, "any_hit"},
        {VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, "closest_hit"}, {VK_SHADER_STAGE_MISS_BIT_KHR, "miss"},
        {VK_SHADER_STAGE_INTERSECTION_BIT_KHR, "intersection"}, {VK_SHADER_STAGE_CALLABLE_BIT_KHR, "callable"},
    };
    out[0] = 0; size_t used = 0;
    for (size_t i = 0; i < sizeof table / sizeof *table; ++i)
        if (f & table[i].bit)
            used += (size_t) snprintf(out + used, used < n ? n - used : 0, "%s%s", used ? "," : "", table[i].name);
    if (!used) snprintf(out, n, "none");
}

int main(int argc, char **argv) {
    int wanted = argc > 1 ? atoi(argv[1]) : -1;
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_4;
    app.pApplicationName = "coopmat-info";
    VkInstanceCreateInfo inst = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    inst.pApplicationInfo = &app;
    VkInstance instance;
    CHECK(vkCreateInstance(&inst, NULL, &instance));

    uint32_t count = 0;
    CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
    VkPhysicalDevice *devices = calloc(count, sizeof *devices);
    CHECK(vkEnumeratePhysicalDevices(instance, &count, devices));

    for (uint32_t i = 0; i < count; ++i) {
        if (wanted >= 0 && (uint32_t) wanted != i) continue;
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        printf("device %u: %s\n", i, props.deviceName);
        printf("  vendor=0x%04x device=0x%04x api=%u.%u.%u driver=0x%08x type=%d\n",
               props.vendorID, props.deviceID, VK_VERSION_MAJOR(props.apiVersion),
               VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion),
               props.driverVersion, (int) props.deviceType);
        printf("  limits.maxStorageBufferRange=%" PRIu32 " maxPushConstantsSize=%u\n",
               props.limits.maxStorageBufferRange, props.limits.maxPushConstantsSize);

        VkPhysicalDeviceVulkan13Properties v13p = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        VkPhysicalDeviceSubgroupProperties sub = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssc = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
        VkPhysicalDeviceCooperativeMatrixPropertiesKHR cm = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
        sub.pNext = &ssc; ssc.pNext = &v13p; v13p.pNext = &cm;
        VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &sub;
        vkGetPhysicalDeviceProperties2(devices[i], &p2);

        char st[256];
        stages(v13p.requiredSubgroupSizeStages, st, sizeof st);
        printf("  subgroup: min=%u max=%u requiredStages=%s\n",
               v13p.minSubgroupSize, v13p.maxSubgroupSize, st);
        stages(ssc.requiredSubgroupSizeStages, st, sizeof st);
        printf("  subgroupSizeControl: min=%u max=%u maxWorkgroupSubgroups=%u requiredStages=%s\n",
               ssc.minSubgroupSize, ssc.maxSubgroupSize, ssc.maxComputeWorkgroupSubgroups, st);
        printf("  core subgroup: size=%u supportedOperations=0x%x\n",
               sub.subgroupSize, sub.supportedOperations);
        printf("  coopMatrixSupportedStages: ");
        stages(cm.cooperativeMatrixSupportedStages, st, sizeof st);
        printf("%s\n", st);

        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(devices[i], NULL, &ec, NULL);
        VkExtensionProperties *exts = calloc(ec, sizeof *exts);
        vkEnumerateDeviceExtensionProperties(devices[i], NULL, &ec, exts);
        for (uint32_t e = 0; e < ec; ++e)
            if (strstr(exts[e].extensionName, "ooperative") || strstr(exts[e].extensionName, "Matrix"))
                printf("  ext: %s\n", exts[e].extensionName);

        VkPhysicalDeviceVulkan11Features v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features v13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 feats = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        feats.pNext = &v11; v11.pNext = &v12; v12.pNext = &v13; v13.pNext = &cmf;
        vkGetPhysicalDeviceFeatures2(devices[i], &feats);
        printf("  features: cooperativeMatrix=%d shaderFloat16=%d shaderInt8=%d\n",
               cmf.cooperativeMatrix, v12.shaderFloat16, v12.shaderInt8);
        printf("            storageBuffer16BitAccess=%d subgroupSizeControl=%d shaderIntegerDotProduct=%d robustBufferAccess=%d\n",
               v11.storageBuffer16BitAccess, v13.subgroupSizeControl, v13.shaderIntegerDotProduct,
               feats.features.robustBufferAccess);

        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get_matrix =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (!get_matrix) { puts("  coopmatrix: query entry point unavailable"); continue; }
        uint32_t mc = 0;
        CHECK(get_matrix(devices[i], &mc, NULL));
        VkCooperativeMatrixPropertiesKHR *rows = calloc(mc ? mc : 1, sizeof *rows);
        for (uint32_t r = 0; r < mc; ++r) rows[r].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        CHECK(get_matrix(devices[i], &mc, rows));
        printf("  coopmatrix shapes: %u\n", mc);
        for (uint32_t r = 0; r < mc; ++r)
            printf("    %3ux%-3ux%-3u A=%-4s B=%-4s C=%-4s R=%-4s sat=%d\n",
                   rows[r].MSize, rows[r].NSize, rows[r].KSize, component(rows[r].AType),
                   component(rows[r].BType), component(rows[r].CType), component(rows[r].ResultType),
                   rows[r].saturatingAccumulation);
        free(rows); free(exts);
        printf("\n");
    }
    free(devices);
    vkDestroyInstance(instance, NULL);
    return 0;
}
