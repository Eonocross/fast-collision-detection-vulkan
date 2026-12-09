layout(std430, binding = 0) buffer Arena { uint words[]; };
#ifdef FCD_REFIT
layout(std430, binding = 1) buffer VectorArena { uvec4 vectors[]; };
#else
layout(std430, binding = 1) readonly buffer VectorArena { uvec4 vectors[]; };
#endif
layout(std140, binding = 2) uniform Topology { uvec4 treeMetadata[10]; };
layout(push_constant) uniform Step {
    uint positions;
    uint adjacency;
    uint level;
    float radius2;
    uint workOffset;
} pc;

const uint invalidId = 0xffffffffu;

struct Tree {
    uint primitives, primitiveCount, queryCount, results, warm, order;
    uint root, bounds, scratchA, scratchB, idMasks, counter;
};

Tree treeAt(uint index) {
    uint base = index * 5u;
    uvec4 a = treeMetadata[base], b = treeMetadata[base + 1], c = treeMetadata[base + 2];
    return Tree(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w);
}

uint divUp(uint count, uint shift) {
    return count == 0 ? 0 : ((count - 1) >> shift) + 1;
}

uint levelOffset(uint meta, uint level) {
    return treeMetadata[meta * 5u + 3u + (level >> 2u)][level & 3u];
}

vec3 loadVec3(uint offset) {
    return uintBitsToFloat(uvec3(words[offset], words[offset + 1], words[offset + 2]));
}

vec3 position(uint vertex) {
    return uintBitsToFloat(vectors[(pc.positions >> 2u) + vertex]).xyz;
}

uvec4 primitive(Tree tree, uint index) {
    return vectors[(tree.primitives >> 2u) + index];
}

uint outwardHalf(float value, bool upper) {
    uint bits = packHalf2x16(vec2(value, 0)) & 0xffffu;
    float rounded = unpackHalf2x16(bits).x;
    if (upper ? rounded < value : rounded > value) {
        bool negative = (bits & 0x8000u) != 0;
        if ((bits & 0x7fffu) == 0) return upper ? 1u : 0x8001u;
        bits = (upper != negative) ? bits + 1u : bits - 1u;
    }
    return bits;
}
