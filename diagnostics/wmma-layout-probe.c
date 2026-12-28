/* Host side for diagnostics/shaders/wmma_layout_probe.comp.
 *
 * Creates one pipeline per (type, subgroup size) with an explicit required
 * subgroup size, dispatches a single wave twice (positional A, then positional
 * B), and decodes lane,element -> row,col for the operand and accumulator
 * fragments. This yields the RDNA4 counterpart of the gfx11 accumulator rule
 * hardcoded in the WMMA kernels (row=2*e+lane/16, col=lane%16).
 *
 * Build: cc -O2 diagnostics/wmma-layout-probe.c -o build/wmma-layout-probe -lvulkan
 * Run:   build/wmma-layout-probe [f16|i8] [32|64]   (default: all four)
 * Requires: build/wmma_probe_<type>_<size>.spv (rake diagnostics).
 */
#include <vulkan/vulkan.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "%s -> %d\n", #x, r_); exit(1); } } while (0)

/* IEEE 754 binary16 round-to-nearest-even for small integers (exact). */
static uint16_t half_bits(unsigned v) {
    float f = (float) v; uint32_t b; memcpy(&b, &f, 4);
    uint32_t sign = b >> 31, exp = (b >> 23 & 0xFF) - 127, man = b & 0x7FFFFF;
    if (exp > 15 || (exp == 0 && man == 0 && v == 0)) return (uint16_t) (sign << 15);
    return (uint16_t) (sign << 15 | (exp + 15) << 10 | man >> 13);
}
static unsigned half_value(uint16_t h) {
    unsigned sign = h >> 15, exp = h >> 10 & 31, man = h & 1023;
    float f = exp ? ldexpf((float) (man | 1024), (int) exp - 25)
                  : (float) man * 5.9604644775390625e-8f;
    return (unsigned) (sign ? -(int) lrintf(f) : (int) lrintf(f));
}

typedef struct { VkDevice device; VkPhysicalDevice gpu; VkQueue queue;
    VkDescriptorSetLayout layout; VkPipelineLayout pipe_layout; VkDescriptorPool pool; } Ctx;

static uint32_t family_index;

static void alloc_memory(Ctx *c, VkBuffer buf, VkDeviceMemory *mem) {
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(c->device, buf, &req);
    uint32_t type = 0; VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
        if (req.memoryTypeBits & (1u << i) &&
            (props.memoryTypes[i].propertyFlags &
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { type = i; break; }
    VkMemoryAllocateInfo alloc = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size; alloc.memoryTypeIndex = type;
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, mem));
    CHECK(vkBindBufferMemory(c->device, buf, *mem, 0));
}

static void make_buffer(Ctx *c, VkDeviceSize bytes, VkBuffer *buf, VkDeviceMemory *mem, void **map) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    CHECK(vkCreateBuffer(c->device, &bi, NULL, buf));
    alloc_memory(c, *buf, mem);
    CHECK(vkMapMemory(c->device, *mem, 0, bytes, 0, map));
}

static unsigned *run(Ctx *c, const uint32_t *spv, size_t words, uint32_t size, uint32_t max_e,
                     int i8, const uint16_t *operands16, const int8_t *operands8) {
    VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.pCode = spv; smci.codeSize = words * 4;
    VkShaderModule module;
    CHECK(vkCreateShaderModule(c->device, &smci, NULL, &module));

    VkDescriptorSetLayoutBinding binding[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo sl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sl.bindingCount = 2; sl.pBindings = binding;
    VkDescriptorSetLayout set_layout;
    CHECK(vkCreateDescriptorSetLayout(c->device, &sl, NULL, &set_layout));
    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1; pl.pSetLayouts = &set_layout;
    pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &push;
    VkPipelineLayout pipeline_layout;
    CHECK(vkCreatePipelineLayout(c->device, &pl, NULL, &pipeline_layout));

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    wave.requiredSubgroupSize = size;
    uint32_t spec_value = size;
    VkSpecializationMapEntry entry = {0, 0, 4};
    VkSpecializationInfo spec = {1, &entry, 4, &spec_value};
    VkPipelineShaderStageCreateInfo stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = module; stage.pName = "main";
    stage.pNext = &wave; stage.pSpecializationInfo = &spec;
    VkComputePipelineCreateInfo cp = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = stage; cp.layout = pipeline_layout;
    VkPipeline pipeline;
    VkResult rc = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &cp, NULL, &pipeline);
    vkDestroyShaderModule(c->device, module, NULL);
    if (rc != VK_SUCCESS) { fprintf(stderr, "pipeline size=%u -> %d\n", size, rc); return NULL; }

    size_t operand_bytes = i8 ? 1024 : 2048;
    size_t dump_bytes = (size_t) 2 * size * 3 * max_e * 4;
    VkBuffer obuf, dbuf; VkDeviceMemory omem, dmem; void *omap, *dmap;
    make_buffer(c, operand_bytes, &obuf, &omem, &omap);
    make_buffer(c, dump_bytes, &dbuf, &dmem, &dmap);
    memcpy(omap, i8 ? (void *) operands8 : (void *) operands16, operand_bytes);

    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dp = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = 2; dp.poolSizeCount = 1; dp.pPoolSizes = &ps;
    VkDescriptorPool pool; CHECK(vkCreateDescriptorPool(c->device, &dp, NULL, &pool));
    VkDescriptorSet sets[2]; VkDescriptorSetAllocateInfo sa = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sa.descriptorPool = pool; sa.descriptorSetCount = 2;
    sa.pSetLayouts = (VkDescriptorSetLayout[2]) {set_layout, set_layout};
    CHECK(vkAllocateDescriptorSets(c->device, &sa, sets));
    VkDescriptorBufferInfo ob = {obuf, 0, operand_bytes}, db0 = {dbuf, 0, dump_bytes / 2},
                         db1 = {dbuf, dump_bytes / 2, dump_bytes / 2};
    for (int m = 0; m < 2; ++m) {
        VkWriteDescriptorSet writes[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, sets[m], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &ob, NULL},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, sets[m], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, m ? &db1 : &db0, NULL}};
        vkUpdateDescriptorSets(c->device, 2, writes, 0, NULL);
    }

    VkCommandPoolCreateInfo pc = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pc.queueFamilyIndex = family_index;
    VkCommandPool commands; CHECK(vkCreateCommandPool(c->device, &pc, NULL, &commands));
    VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = commands; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 2;
    VkCommandBuffer cmdbuf[2]; CHECK(vkAllocateCommandBuffers(c->device, &ca, cmdbuf));
    VkFenceCreateInfo fc = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence; CHECK(vkCreateFence(c->device, &fc, NULL, &fence));
    for (int m = 0; m < 2; ++m) {
        VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmdbuf[m], &begin);
        vkCmdBindPipeline(cmdbuf[m], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmdbuf[m], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &sets[m], 0, NULL);
        vkCmdPushConstants(cmdbuf[m], pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &m);
        vkCmdDispatch(cmdbuf[m], 1, 1, 1);
        vkEndCommandBuffer(cmdbuf[m]);
        VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1; submit.pCommandBuffers = &cmdbuf[m];
        CHECK(vkQueueSubmit(c->queue, 1, &submit, fence));
        CHECK(vkWaitForFences(c->device, 1, &fence, VK_TRUE, ~0ull));
        vkResetFences(c->device, 1, &fence);
    }
    vkDeviceWaitIdle(c->device);
    unsigned *result = malloc(dump_bytes);
    memcpy(result, dmap, dump_bytes);
    vkUnmapMemory(c->device, omem); vkUnmapMemory(c->device, dmem);
    vkDestroyBuffer(c->device, obuf, NULL); vkDestroyBuffer(c->device, dbuf, NULL);
    vkFreeMemory(c->device, omem, NULL); vkFreeMemory(c->device, dmem, NULL);
    vkDestroyPipeline(c->device, pipeline, NULL);
    vkDestroyDescriptorPool(c->device, pool, NULL);
    vkDestroyDescriptorSetLayout(c->device, set_layout, NULL);
    vkDestroyPipelineLayout(c->device, pipeline_layout, NULL);
    vkDestroyCommandPool(c->device, commands, NULL); vkDestroyFence(c->device, fence, NULL);
    return result;
}

static void report(const char *title, const unsigned *dump, uint32_t size, uint32_t max_e,
                   int i8, int fragment, int positional_is_b) {
    /* fragment: 0=C,1=A,2=B; positional: which mode carries the codes */
    printf("%s\n", title);
    int seen[256]; memset(seen, 0, sizeof seen);
    for (uint32_t lane = 0; lane < size; ++lane) {
        printf("  lane %2u:", lane);
        for (uint32_t e = 0; e < max_e; ++e) {
            unsigned word = dump[fragment * size * max_e + lane * max_e + e];
            unsigned code;
            if (i8) code = word & 0xFF;
            else { float f; memcpy(&f, &word, 4); code = (unsigned) lrintf(f); }
            unsigned row = code >> 4, col = code & 15;
            if (positional_is_b) { unsigned t = row; row = col; col = t; } /* B[k][j]: code=j*16+k */
            printf(" (%2u,%2u)", row, col);
            seen[row * 16 + col]++;
        }
        printf("\n");
    }
    int unique = 1, total = 0;
    for (int i = 0; i < 256; ++i) { if (seen[i] != 1) unique = 0; total += seen[i] > 0; }
    printf("  -> %d distinct positions, bijection=%s\n\n", total, unique ? "yes" : "NO");
}

int main(int argc, char **argv) {
    int do_f16 = argc < 3, do_i8 = argc < 3;
    int do32 = argc < 3, do64 = argc < 3;
    if (argc >= 3) { do_f16 = !strcmp(argv[1], "f16"); do_i8 = !strcmp(argv[1], "i8");
                     do32 = atoi(argv[2]) == 32; do64 = atoi(argv[2]) == 64; }
    const char *path = getenv("PROBE_SPV"); if (!path) path = "build";

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3; app.pApplicationName = "wmma-layout-probe";
    VkInstanceCreateInfo inst = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    inst.pApplicationInfo = &app;
    VkInstance instance; CHECK(vkCreateInstance(&inst, NULL, &instance));
    uint32_t count = 0; CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
    VkPhysicalDevice *devices = calloc(count, sizeof *devices);
    CHECK(vkEnumeratePhysicalDevices(instance, &count, devices));
    VkPhysicalDevice gpu = devices[0];
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(devices[i], &p);
        if (p.vendorID == 0x1002 && strstr(p.deviceName, "GFX12")) gpu = devices[i];
        if (p.vendorID == 0x1002 && gpu == devices[0]) gpu = devices[i];
    }
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(gpu, &props);
    printf("device: %s\n", props.deviceName);
    family_index = 0;

    const char *exts[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
                          VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME};
    VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.enabledExtensionCount = 2; di.ppEnabledExtensionNames = exts;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, NULL);
    VkQueueFamilyProperties *fam = calloc(count, sizeof *fam);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, fam);
    while (family_index < count && !(fam[family_index].queueFlags & VK_QUEUE_COMPUTE_BIT)) family_index++;
    float prio = 1;
    VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family_index; qi.queueCount = 1; qi.pQueuePriorities = &prio;
    di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;
    VkPhysicalDeviceVulkan11Features v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, NULL,
        .storageBuffer16BitAccess = VK_TRUE};
    VkPhysicalDeviceVulkan12Features v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v11,
        .shaderFloat16 = VK_TRUE, .shaderInt8 = VK_TRUE};
    VkPhysicalDeviceVulkan13Features v13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &v12,
        .subgroupSizeControl = VK_TRUE};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &v13, VK_TRUE};
    di.pNext = &cmf;
    Ctx ctx = {0}; ctx.gpu = gpu;
    CHECK(vkCreateDevice(gpu, &di, NULL, &ctx.device));
    vkGetDeviceQueue(ctx.device, family_index, 0, &ctx.queue);

    /* operands: Apos, Aid, Bid, Bpos as 4 consecutive 16x16 blocks */
    uint16_t halves[1024]; int8_t bytes8[1024];
    for (int i = 0; i < 256; ++i) {
        unsigned pos = (unsigned) i;                 /* row*16+col */
        unsigned id = (i >> 4) == (i & 15);          /* identity */
        halves[0 * 256 + i] = half_bits(pos);        /* Apos */
        halves[1 * 256 + i] = half_bits(id);         /* Aid */
        halves[2 * 256 + i] = half_bits(id);         /* Bid */
        halves[3 * 256 + i] = half_bits(pos);        /* Bpos */
        bytes8[0 * 256 + i] = (int8_t) ((int) pos - 128);
        bytes8[1 * 256 + i] = id ? 1 : 0;
        bytes8[2 * 256 + i] = id ? 1 : 0;
        bytes8[3 * 256 + i] = (int8_t) ((int) pos - 128);
    }

    struct { int i8; uint32_t size; } cases[] = {{0, 32}, {0, 64}, {1, 32}, {1, 64}};
    for (size_t t = 0; t < 4; ++t) {
        if (!cases[t].i8 && !do_f16) continue;
        if (cases[t].i8 && !do_i8) continue;
        if (cases[t].size == 32 && !do32) continue;
        if (cases[t].size == 64 && !do64) continue;
        char file[256];
        snprintf(file, sizeof file, "%s/wmma_probe_%s_%u.spv", path, cases[t].i8 ? "i8" : "f16", cases[t].size);
        FILE *f = fopen(file, "rb");
        if (!f) { fprintf(stderr, "missing %s\n", file); continue; }
        fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
        uint32_t *spv = malloc(len); fread(spv, 1, len, f); fclose(f);
        uint32_t max_e = 256 / cases[t].size;
        unsigned *dump = run(&ctx, spv, len / 4, cases[t].size, max_e, cases[t].i8, halves, bytes8);
        free(spv);
        if (!dump) continue;
        char title[128];
        snprintf(title, sizeof title, "== %s wave%u: accumulator fragment (C)",
                 cases[t].i8 ? "s8*s8->s32" : "f16*f16->f32", cases[t].size);
        report(title, dump, cases[t].size, max_e, cases[t].i8, 0, 0);
        snprintf(title, sizeof title, "== %s wave%u: A operand fragment (mode 0)",
                 cases[t].i8 ? "s8*s8->s32" : "f16*f16->f32", cases[t].size);
        report(title, dump, cases[t].size, max_e, cases[t].i8, 1, 0);
        snprintf(title, sizeof title, "== %s wave%u: B operand fragment (mode 1, column-major)",
                 cases[t].i8 ? "s8*s8->s32" : "f16*f16->f32", cases[t].size);
        unsigned *second = dump + (size_t) cases[t].size * 3 * max_e;
        report(title, second, cases[t].size, max_e, cases[t].i8, 2, 1);
        free(dump);
    }
    vkDestroyDevice(ctx.device, NULL);
    vkDestroyInstance(instance, NULL);
    return 0;
}
