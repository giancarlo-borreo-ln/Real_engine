/**
 * @file re_import.c
 * @brief Bounded glTF 2.0 / GLB / OBJ character importer.
 */

#include "re_import.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RI_MAGIC_LIVE 0x52494d50u
#define RI_MAGIC_DEAD 0x44454144u
#define RI_Q20 1048576.0
#define RI_PI 3.14159265358979323846f
#define RI_HALF_SQRT2 0.70710678118654752440f

/* ------------------------------------------------------------------ */
/* Small helpers                                                       */
/* ------------------------------------------------------------------ */

static bool ri_finite(double v)
{
    return isfinite(v) != 0;
}

static ReImportStatus ri_size_mul(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return RE_IMPORT_ERR_BOUNDS;
    }
    *out = a * b;
    return RE_IMPORT_OK;
}

static uint32_t ri_rd_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static float ri_rd_f32(const uint8_t *p)
{
    uint32_t bits = ri_rd_u32(p);
    float f;

    memcpy(&f, &bits, sizeof f);
    return f;
}

/* ------------------------------------------------------------------ */
/* Minimal bounded JSON DOM                                            */
/* ------------------------------------------------------------------ */

typedef enum JType {
    J_NULL = 0,
    J_BOOL,
    J_NUM,
    J_STR,
    J_ARR,
    J_OBJ
} JType;

typedef struct JVal {
    JType type;
    bool boolean;
    double number;
    char *str;
    size_t len;
    char *key;
    size_t key_len;
    struct JVal *child;
    struct JVal *next;
} JVal;

typedef struct JParser {
    const char *p;
    const char *end;
    uint32_t depth;
    uint32_t nodes;
    int err; /* 0 ok, 1 syntax/bounds, 2 oom */
} JParser;

#define RI_JSON_MAX_DEPTH 128u
#define RI_JSON_MAX_NODES (1u << 20)

static void jfree(JVal *v)
{
    while (v != NULL) {
        JVal *next = v->next;

        free(v->str);
        free(v->key);
        jfree(v->child);
        free(v);
        v = next;
    }
}

static JVal *jnew(JParser *p)
{
    JVal *v;

    if (p->nodes >= RI_JSON_MAX_NODES) {
        p->err = 1;
        return NULL;
    }
    v = (JVal *)calloc(1u, sizeof *v);
    if (v == NULL) {
        p->err = 2;
        return NULL;
    }
    ++p->nodes;
    return v;
}

static void jskip(JParser *p)
{
    while (p->p < p->end) {
        char c = *p->p;

        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++p->p;
        } else {
            break;
        }
    }
}

static int jhex(char c)
{
    if (c >= '0' && c <= '9') {
        return (int)(c - '0');
    }
    if (c >= 'a' && c <= 'f') {
        return (int)(c - 'a') + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return (int)(c - 'A') + 10;
    }
    return -1;
}

static size_t utf8_put(char *out, uint32_t cp)
{
    if (cp <= 0x7Fu) {
        out[0] = (char)cp;
        return 1u;
    }
    if (cp <= 0x7FFu) {
        out[0] = (char)(0xC0u | (cp >> 6u));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp <= 0xFFFFu) {
        out[0] = (char)(0xE0u | (cp >> 12u));
        out[1] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    out[0] = (char)(0xF0u | (cp >> 18u));
    out[1] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
    out[2] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
    out[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4u;
}

/* Parses a JSON string.  On success returns a malloc'd decoded buffer. */
static char *jstring(JParser *p, size_t *out_len)
{
    char *buf;
    size_t cap;
    size_t used = 0u;

    if (p->p >= p->end || *p->p != '"') {
        p->err = 1;
        return NULL;
    }
    ++p->p;
    cap = (size_t)(p->end - p->p) + 1u;
    buf = (char *)malloc(cap);
    if (buf == NULL) {
        p->err = 2;
        return NULL;
    }
    while (p->p < p->end) {
        unsigned char c = (unsigned char)*p->p++;

        if (c == '"') {
            buf[used] = '\0';
            *out_len = used;
            return buf;
        }
        if (c < 0x20u) {
            free(buf);
            p->err = 1;
            return NULL;
        }
        if (c != '\\') {
            buf[used++] = (char)c;
            continue;
        }
        if (p->p >= p->end) {
            free(buf);
            p->err = 1;
            return NULL;
        }
        c = (unsigned char)*p->p++;
        switch (c) {
        case '"': buf[used++] = '"'; break;
        case '\\': buf[used++] = '\\'; break;
        case '/': buf[used++] = '/'; break;
        case 'b': buf[used++] = '\b'; break;
        case 'f': buf[used++] = '\f'; break;
        case 'n': buf[used++] = '\n'; break;
        case 'r': buf[used++] = '\r'; break;
        case 't': buf[used++] = '\t'; break;
        case 'u': {
            uint32_t cp = 0u;
            uint32_t i;

            if ((size_t)(p->end - p->p) < 4u) {
                free(buf);
                p->err = 1;
                return NULL;
            }
            for (i = 0u; i < 4u; ++i) {
                int h = jhex(*p->p++);

                if (h < 0) {
                    free(buf);
                    p->err = 1;
                    return NULL;
                }
                cp = (cp << 4u) | (uint32_t)h;
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                uint32_t lo = 0u;
                uint32_t j;

                if ((size_t)(p->end - p->p) < 6u || p->p[0] != '\\' ||
                    p->p[1] != 'u') {
                    free(buf);
                    p->err = 1;
                    return NULL;
                }
                p->p += 2;
                for (j = 0u; j < 4u; ++j) {
                    int h = jhex(*p->p++);

                    if (h < 0) {
                        free(buf);
                        p->err = 1;
                        return NULL;
                    }
                    lo = (lo << 4u) | (uint32_t)h;
                }
                if (lo < 0xDC00u || lo > 0xDFFFu) {
                    free(buf);
                    p->err = 1;
                    return NULL;
                }
                cp = 0x10000u + ((cp - 0xD800u) << 10u) +
                     (lo - 0xDC00u);
            }
            used += utf8_put(buf + used, cp);
            break;
        }
        default:
            free(buf);
            p->err = 1;
            return NULL;
        }
    }
    free(buf);
    p->err = 1;
    return NULL;
}

static JVal *jvalue(JParser *p);

static JVal *jnumber(JParser *p)
{
    const char *start = p->p;
    char tmp[64];
    size_t len;
    char *endp = NULL;
    double d;

    if (p->p < p->end && *p->p == '-') {
        ++p->p;
    }
    while (p->p < p->end && *p->p >= '0' && *p->p <= '9') {
        ++p->p;
    }
    if (p->p < p->end && *p->p == '.') {
        ++p->p;
        while (p->p < p->end && *p->p >= '0' && *p->p <= '9') {
            ++p->p;
        }
    }
    if (p->p < p->end && (*p->p == 'e' || *p->p == 'E')) {
        ++p->p;
        if (p->p < p->end && (*p->p == '+' || *p->p == '-')) {
            ++p->p;
        }
        while (p->p < p->end && *p->p >= '0' && *p->p <= '9') {
            ++p->p;
        }
    }
    len = (size_t)(p->p - start);
    if (len == 0u || len >= sizeof tmp) {
        p->err = 1;
        return NULL;
    }
    memcpy(tmp, start, len);
    tmp[len] = '\0';
    d = strtod(tmp, &endp);
    if (endp == NULL || *endp != '\0' || !ri_finite(d)) {
        p->err = 1;
        return NULL;
    }
    {
        JVal *v = jnew(p);

        if (v == NULL) {
            return NULL;
        }
        v->type = J_NUM;
        v->number = d;
        return v;
    }
}

static JVal *jarray(JParser *p)
{
    JVal *arr = jnew(p);
    JVal **tail;

    if (arr == NULL) {
        return NULL;
    }
    arr->type = J_ARR;
    tail = &arr->child;
    ++p->p;
    jskip(p);
    if (p->p < p->end && *p->p == ']') {
        ++p->p;
        return arr;
    }
    for (;;) {
        JVal *item = jvalue(p);

        if (item == NULL) {
            jfree(arr);
            return NULL;
        }
        *tail = item;
        tail = &item->next;
        jskip(p);
        if (p->p >= p->end) {
            jfree(arr);
            p->err = 1;
            return NULL;
        }
        if (*p->p == ',') {
            ++p->p;
            jskip(p);
            continue;
        }
        if (*p->p == ']') {
            ++p->p;
            return arr;
        }
        jfree(arr);
        p->err = 1;
        return NULL;
    }
}

static JVal *jobject(JParser *p)
{
    JVal *obj = jnew(p);
    JVal **tail;

    if (obj == NULL) {
        return NULL;
    }
    obj->type = J_OBJ;
    tail = &obj->child;
    ++p->p;
    jskip(p);
    if (p->p < p->end && *p->p == '}') {
        ++p->p;
        return obj;
    }
    for (;;) {
        JVal *item;
        char *key;
        size_t key_len = 0u;

        jskip(p);
        key = jstring(p, &key_len);
        if (key == NULL) {
            jfree(obj);
            return NULL;
        }
        jskip(p);
        if (p->p >= p->end || *p->p != ':') {
            free(key);
            jfree(obj);
            p->err = 1;
            return NULL;
        }
        ++p->p;
        item = jvalue(p);
        if (item == NULL) {
            free(key);
            jfree(obj);
            return NULL;
        }
        item->key = key;
        item->key_len = key_len;
        *tail = item;
        tail = &item->next;
        jskip(p);
        if (p->p >= p->end) {
            jfree(obj);
            p->err = 1;
            return NULL;
        }
        if (*p->p == ',') {
            ++p->p;
            continue;
        }
        if (*p->p == '}') {
            ++p->p;
            return obj;
        }
        jfree(obj);
        p->err = 1;
        return NULL;
    }
}

static JVal *jvalue(JParser *p)
{
    JVal *v;

    jskip(p);
    if (p->p >= p->end) {
        p->err = 1;
        return NULL;
    }
    if (p->depth >= RI_JSON_MAX_DEPTH) {
        p->err = 1;
        return NULL;
    }
    switch (*p->p) {
    case '{':
        ++p->depth;
        v = jobject(p);
        --p->depth;
        return v;
    case '[':
        ++p->depth;
        v = jarray(p);
        --p->depth;
        return v;
    case '"': {
        size_t len = 0u;
        char *s = jstring(p, &len);

        if (s == NULL) {
            return NULL;
        }
        v = jnew(p);
        if (v == NULL) {
            free(s);
            return NULL;
        }
        v->type = J_STR;
        v->str = s;
        v->len = len;
        return v;
    }
    case 't':
        if ((size_t)(p->end - p->p) >= 4u &&
            memcmp(p->p, "true", 4u) == 0) {
            p->p += 4;
            v = jnew(p);
            if (v != NULL) {
                v->type = J_BOOL;
                v->boolean = true;
            }
            return v;
        }
        break;
    case 'f':
        if ((size_t)(p->end - p->p) >= 5u &&
            memcmp(p->p, "false", 5u) == 0) {
            p->p += 5;
            v = jnew(p);
            if (v != NULL) {
                v->type = J_BOOL;
                v->boolean = false;
            }
            return v;
        }
        break;
    case 'n':
        if ((size_t)(p->end - p->p) >= 4u &&
            memcmp(p->p, "null", 4u) == 0) {
            p->p += 4;
            v = jnew(p);
            if (v != NULL) {
                v->type = J_NULL;
            }
            return v;
        }
        break;
    default:
        return jnumber(p);
    }
    p->err = 1;
    return NULL;
}

static const JVal *jget(const JVal *obj, const char *key)
{
    const JVal *it;
    size_t klen = strlen(key);

    if (obj == NULL || obj->type != J_OBJ) {
        return NULL;
    }
    for (it = obj->child; it != NULL; it = it->next) {
        if (it->key != NULL && it->key_len == klen &&
            memcmp(it->key, key, klen) == 0) {
            return it;
        }
    }
    return NULL;
}

static const JVal *jat(const JVal *arr, size_t i)
{
    const JVal *it;

    if (arr == NULL || arr->type != J_ARR) {
        return NULL;
    }
    for (it = arr->child; it != NULL; it = it->next) {
        if (i == 0u) {
            return it;
        }
        --i;
    }
    return NULL;
}

static size_t jlen(const JVal *arr)
{
    const JVal *it;
    size_t n = 0u;

    if (arr == NULL || arr->type != J_ARR) {
        return 0u;
    }
    for (it = arr->child; it != NULL; it = it->next) {
        ++n;
    }
    return n;
}

static bool jstr_eq(const JVal *v, const char *s)
{
    size_t n = strlen(s);

    return v != NULL && v->type == J_STR && v->len == n &&
           memcmp(v->str, s, n) == 0;
}

static bool juint(const JVal *v, uint64_t *out)
{
    double d;
    uint64_t u;

    if (v == NULL || v->type != J_NUM) {
        return false;
    }
    d = v->number;
    if (!(d >= 0.0) || d > 9007199254740992.0) {
        return false;
    }
    u = (uint64_t)d;
    if ((double)u != d) {
        return false;
    }
    *out = u;
    return true;
}

static bool jnum(const JVal *v, double *out)
{
    if (v == NULL || v->type != J_NUM || !ri_finite(v->number)) {
        return false;
    }
    *out = v->number;
    return true;
}

/* ------------------------------------------------------------------ */
/* glTF container, buffers and accessors                               */
/* ------------------------------------------------------------------ */

typedef struct GBuf {
    const uint8_t *data;
    size_t len;
    bool owned;
} GBuf;

typedef struct Gltf {
    JVal *root;
    const uint8_t *bin;
    size_t bin_len;
    bool rotate;
    uint32_t buffer_count;
    GBuf buffers[64];
    const JVal *accessors;
    const JVal *buffer_views;
    const JVal *meshes;
    const JVal *nodes;
    const JVal *skins;
    const JVal *animations;
    const JVal *materials;
    const JVal *textures;
} Gltf;

static void gltf_free(Gltf *g)
{
    uint32_t i;

    if (g == NULL) {
        return;
    }
    for (i = 0u; i < g->buffer_count; ++i) {
        if (g->buffers[i].owned) {
            free((void *)g->buffers[i].data);
        }
    }
    jfree(g->root);
    g->root = NULL;
    g->buffer_count = 0u;
}

static int b64val(char c)
{
    if (c >= 'A' && c <= 'Z') {
        return (int)(c - 'A');
    }
    if (c >= 'a' && c <= 'z') {
        return (int)(c - 'a') + 26;
    }
    if (c >= '0' && c <= '9') {
        return (int)(c - '0') + 52;
    }
    if (c == '+') {
        return 62;
    }
    if (c == '/') {
        return 63;
    }
    return -1;
}

static uint8_t *b64decode(const char *src, size_t n, size_t *out_len)
{
    uint8_t *out;
    size_t cap = (n / 4u + 1u) * 3u;
    size_t used = 0u;
    uint32_t acc = 0u;
    uint32_t bits = 0u;
    size_t i;

    out = (uint8_t *)malloc(cap);
    if (out == NULL) {
        return NULL;
    }
    for (i = 0u; i < n; ++i) {
        char c = src[i];
        int v;

        if (c == '=' || c == '\n' || c == '\r' || c == ' ' || c == '\t') {
            continue;
        }
        v = b64val(c);
        if (v < 0) {
            free(out);
            return NULL;
        }
        acc = (acc << 6u) | (uint32_t)v;
        bits += 6u;
        if (bits >= 8u) {
            bits -= 8u;
            out[used++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    *out_len = used;
    return out;
}

static ReImportStatus gltf_buffers(Gltf *g)
{
    const JVal *buffers = jget(g->root, "buffers");
    size_t n = jlen(buffers);
    size_t i;

    if (n > 64u) {
        return RE_IMPORT_ERR_COUNT;
    }
    g->buffer_count = (uint32_t)n;
    for (i = 0u; i < n; ++i) {
        const JVal *b = jat(buffers, i);
        const JVal *uri = jget(b, "uri");
        uint64_t declared = 0u;
        GBuf *dst = &g->buffers[i];

        if (uri == NULL) {
            if (i != 0u || g->bin == NULL) {
                return RE_IMPORT_ERR_BOUNDS;
            }
            dst->data = g->bin;
            dst->len = g->bin_len;
        } else {
            const char *comma;
            size_t uri_len;
            size_t payload;

            if (uri->type != J_STR) {
                return RE_IMPORT_ERR_BOUNDS;
            }
            if (uri->len < 5u ||
                memcmp(uri->str, "data:", 5u) != 0) {
                return RE_IMPORT_ERR_BOUNDS; /* no external files */
            }
            comma = (const char *)memchr(uri->str, ',', uri->len);
            if (comma == NULL) {
                return RE_IMPORT_ERR_BOUNDS;
            }
            uri_len = (size_t)(comma - uri->str);
            payload = uri->len - uri_len - 1u;
            if (uri_len >= 7u &&
                memcmp(comma - 7, ";base64", 7u) != 0) {
                return RE_IMPORT_ERR_BOUNDS;
            }
            dst->data = b64decode(comma + 1, payload, &dst->len);
            if (dst->data == NULL) {
                return RE_IMPORT_ERR_OOM;
            }
            dst->owned = true;
        }
        if (jget(b, "byteLength") != NULL &&
            (!juint(jget(b, "byteLength"), &declared) ||
             declared > dst->len)) {
            return RE_IMPORT_ERR_BOUNDS;
        }
    }
    return RE_IMPORT_OK;
}

typedef struct GAcc {
    uint32_t comp_type;
    uint32_t comp_count;
    uint32_t comp_size;
    size_t count;
    size_t stride;
    const uint8_t *base;
    size_t avail;
    bool normalized;
} GAcc;

static bool acc_type(const JVal *v, uint32_t *count)
{
    if (jstr_eq(v, "SCALAR")) { *count = 1u; return true; }
    if (jstr_eq(v, "VEC2")) { *count = 2u; return true; }
    if (jstr_eq(v, "VEC3")) { *count = 3u; return true; }
    if (jstr_eq(v, "VEC4")) { *count = 4u; return true; }
    if (jstr_eq(v, "MAT4")) { *count = 16u; return true; }
    return false;
}

static bool acc_ctype(uint64_t c, uint32_t *size)
{
    switch (c) {
    case 5120u: case 5121u: *size = 1u; return true;
    case 5122u: case 5123u: *size = 2u; return true;
    case 5125u: case 5126u: *size = 4u; return true;
    default: return false;
    }
}

static ReImportStatus acc_get(const Gltf *g, const JVal *a, bool allow_mat4,
                              GAcc *out)
{
    const JVal *bv;
    uint64_t comp_type;
    uint64_t count;
    uint64_t acc_off;
    uint64_t bv_index;
    uint64_t bv_off;
    uint64_t bv_len;
    const GBuf *buf;
    size_t elem;
    size_t stride;
    uint32_t cc;
    uint32_t cs;
    size_t total;

    memset(out, 0, sizeof *out);
    if (a == NULL || a->type != J_OBJ) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (!acc_type(jget(a, "type"), &cc)) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (cc > 4u && !(allow_mat4 && cc == 16u)) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (!juint(jget(a, "componentType"), &comp_type) ||
        !acc_ctype(comp_type, &cs)) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (!juint(jget(a, "count"), &count) || count == 0u ||
        count > (1ull << 26)) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (jget(a, "sparse") != NULL) {
        return RE_IMPORT_ERR_ACCESSOR; /* unsupported, never guessed */
    }
    if (!juint(jget(a, "byteOffset"), &acc_off)) {
        const JVal *bo = jget(a, "byteOffset");

        if (bo != NULL) {
            return RE_IMPORT_ERR_ACCESSOR;
        }
        acc_off = 0u;
    }
    bv = jget(a, "bufferView");
    if (!juint(bv, &bv_index)) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (bv_index >= (uint64_t)jlen(g->buffer_views)) {
        return RE_IMPORT_ERR_BOUNDS;
    }
    {
        const JVal *view = jat(g->buffer_views, (size_t)bv_index);
        uint64_t buf_index;

        if (!juint(jget(view, "buffer"), &buf_index) ||
            buf_index >= (uint64_t)g->buffer_count) {
            return RE_IMPORT_ERR_BOUNDS;
        }
        if (!juint(jget(view, "byteOffset"), &bv_off)) {
            const JVal *bo = jget(view, "byteOffset");

            if (bo != NULL) {
                return RE_IMPORT_ERR_BOUNDS;
            }
            bv_off = 0u;
        }
        if (!juint(jget(view, "byteLength"), &bv_len)) {
            return RE_IMPORT_ERR_BOUNDS;
        }
        buf = &g->buffers[(size_t)buf_index];
        if (bv_off > (uint64_t)buf->len ||
            bv_len > (uint64_t)buf->len - bv_off) {
            return RE_IMPORT_ERR_BOUNDS;
        }
        {
            uint64_t declared_stride = 0u;
            const JVal *st = jget(view, "byteStride");

            if (st != NULL && !juint(st, &declared_stride)) {
                return RE_IMPORT_ERR_ACCESSOR;
            }
            elem = (size_t)cc * (size_t)cs;
            if (declared_stride != 0u) {
                if (declared_stride < (uint64_t)elem ||
                    declared_stride > 256u ||
                    (declared_stride % (uint64_t)cs) != 0u) {
                    return RE_IMPORT_ERR_ACCESSOR;
                }
                stride = (size_t)declared_stride;
            } else {
                stride = elem;
            }
        }
        out->base = buf->data + (size_t)bv_off;
        out->avail = (size_t)bv_len;
    }
    if ((acc_off % (uint64_t)cs) != 0u) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (ri_size_mul((size_t)count, stride, &total) != RE_IMPORT_OK) {
        return RE_IMPORT_ERR_BOUNDS;
    }
    if (acc_off > (uint64_t)out->avail ||
        total > out->avail - (size_t)acc_off) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    out->comp_type = (uint32_t)comp_type;
    out->comp_count = cc;
    out->comp_size = cs;
    out->count = (size_t)count;
    out->stride = stride;
    out->base += (size_t)acc_off;
    out->normalized = false;
    if (jget(a, "normalized") != NULL) {
        const JVal *nrm = jget(a, "normalized");

        if (nrm->type == J_BOOL && nrm->boolean) {
            out->normalized = true;
        }
    }
    return RE_IMPORT_OK;
}

static double acc_read(const GAcc *a, size_t i, uint32_t k)
{
    const uint8_t *p;

    if (i >= a->count || k >= a->comp_count) {
        return 0.0;
    }
    p = a->base + i * a->stride + (size_t)k * a->comp_size;
    switch (a->comp_type) {
    case 5120u: {
        int8_t v;

        memcpy(&v, p, sizeof v);
        return (double)v;
    }
    case 5121u: {
        uint8_t v = *p;

        return (double)v;
    }
    case 5122u: {
        int16_t v;
        uint16_t u = (uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8u);

        memcpy(&v, &u, sizeof v);
        return (double)v;
    }
    case 5123u: {
        uint16_t v = (uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8u);

        return (double)v;
    }
    case 5125u: return (double)ri_rd_u32(p);
    case 5126u: return (double)ri_rd_f32(p);
    default: return 0.0;
    }
}

static double acc_read_norm(const GAcc *a, size_t i, uint32_t k)
{
    double v = acc_read(a, i, k);

    if (!a->normalized) {
        return v;
    }
    switch (a->comp_type) {
    case 5120u: {
        double m = (v < 0.0) ? 128.0 : 127.0;

        return v / m < -1.0 ? -1.0 : (v / m > 1.0 ? 1.0 : v / m);
    }
    case 5121u: return v / 255.0;
    case 5122u: {
        double m = (v < 0.0) ? 32768.0 : 32767.0;

        return v / m < -1.0 ? -1.0 : (v / m > 1.0 ? 1.0 : v / m);
    }
    case 5123u: return v / 65535.0;
    default: return v;
    }
}

static bool acc_uint(const GAcc *a, size_t i, uint32_t k, uint32_t *out)
{
    if (a->comp_type == 5126u || k >= a->comp_count) {
        return false;
    }
    if (a->comp_type == 5120u || a->comp_type == 5122u) {
        return false; /* indices/joints are unsigned (AC3) */
    }
    *out = (uint32_t)acc_read(a, i, k);
    return true;
}

/* ------------------------------------------------------------------ */
/* Frame conversion and small math                                     */
/* ------------------------------------------------------------------ */

static void ri_rotate_vec(ReVec3 *v, bool rotate)
{
    float x;
    float y;
    float z;

    if (!rotate) {
        return;
    }
    x = v->x;
    y = v->y;
    z = v->z;
    v->x = z;
    v->y = y;
    v->z = -x;
}

static ReQuat ri_frame_quat(ReQuat q, bool rotate)
{
    ReQuat r;
    ReQuat ri;

    if (!rotate) {
        return q;
    }
    r.x = 0.0f;
    r.y = RI_HALF_SQRT2;
    r.z = 0.0f;
    r.w = RI_HALF_SQRT2;
    ri.x = -r.x;
    ri.y = -r.y;
    ri.z = -r.z;
    ri.w = r.w;
    return re_quat_normalize(re_quat_mul(re_quat_mul(r, q), ri));
}

/* Exact AB17 millimetre quantisation, half to even. */
static int64_t ri_quantise(float x)
{
    double d = (double)x;

    if (d > 2.0) {
        return 2000;
    }
    if (d < -2.0) {
        return -2000;
    }
    return (int64_t)nearbyint(d * 1000.0);
}

static bool ri_coord_ok(ReVec3 p)
{
    return ri_quantise(p.x) <= 1900 && ri_quantise(p.x) >= -1900 &&
           ri_quantise(p.y) <= 1900 && ri_quantise(p.y) >= -1900 &&
           ri_quantise(p.z) <= 1900 && ri_quantise(p.z) >= -1900;
}

static bool ri_vec_finite(ReVec3 v)
{
    return isfinite(v.x) != 0 && isfinite(v.y) != 0 && isfinite(v.z) != 0;
}

static bool ri_quat_finite(ReQuat q)
{
    return isfinite(q.x) != 0 && isfinite(q.y) != 0 &&
           isfinite(q.z) != 0 && isfinite(q.w) != 0;
}

/* ------------------------------------------------------------------ */
/* Materials                                                           */
/* ------------------------------------------------------------------ */

static void material_default(ReImportMaterial *m)
{
    memset(m, 0, sizeof *m);
    m->base_color[0] = 1.0f;
    m->base_color[1] = 1.0f;
    m->base_color[2] = 1.0f;
    m->base_color[3] = 1.0f;
    m->metallic = 1.0f;
    m->roughness = 1.0f;
    m->base_color_texture = RE_TEXTURE_NONE;
    m->metallic_roughness_texture = RE_TEXTURE_NONE;
    m->normal_texture = RE_TEXTURE_NONE;
    m->occlusion_texture = RE_TEXTURE_NONE;
    m->emissive_texture = RE_TEXTURE_NONE;
}

static ReImportStatus tex_index(const JVal *obj, const char *field,
                                uint32_t texture_count, uint32_t *dst)
{
    const JVal *t = jget(obj, field);
    uint64_t idx;

    if (t == NULL) {
        *dst = RE_TEXTURE_NONE;
        return RE_IMPORT_OK;
    }
    if (!juint(jget(t, "index"), &idx)) {
        return RE_IMPORT_ERR_TEXTURE;
    }
    if (idx >= (uint64_t)texture_count || idx >= 1024u) {
        return RE_IMPORT_ERR_TEXTURE;
    }
    *dst = (uint32_t)idx;
    return RE_IMPORT_OK;
}

static ReImportStatus parse_materials(const Gltf *g, ReImportedAsset *a)
{
    size_t m = jlen(g->materials);
    size_t t = jlen(g->textures);
    size_t i;

    if (m > RE_CHARACTER_MAX_MATERIALS) {
        return RE_IMPORT_ERR_COUNT;
    }
    if (t > 1024u) {
        return RE_IMPORT_ERR_COUNT;
    }
    a->material_count = (uint32_t)m;
    a->texture_count = (uint32_t)t;
    for (i = 0u; i < m; ++i) {
        const JVal *src = jat(g->materials, i);
        const JVal *pbr = jget(src, "pbrMetallicRoughness");
        ReImportMaterial *dst = &a->materials[i];
        const JVal *arr;
        double d;
        size_t k;

        material_default(dst);
        if (pbr != NULL) {
            arr = jget(pbr, "baseColorFactor");
            if (arr != NULL) {
                if (jlen(arr) != 4u) {
                    return RE_IMPORT_ERR_MATERIAL;
                }
                for (k = 0u; k < 4u; ++k) {
                    if (!jnum(jat(arr, k), &d)) {
                        return RE_IMPORT_ERR_MATERIAL;
                    }
                    d = d < 0.0 ? 0.0 : (d > 1.0 ? 1.0 : d);
                    dst->base_color[k] = (float)d;
                }
            }
            if (jget(pbr, "metallicFactor") != NULL) {
                if (!jnum(jget(pbr, "metallicFactor"), &d)) {
                    return RE_IMPORT_ERR_MATERIAL;
                }
                dst->metallic = (float)(d < 0.0 ? 0.0 : (d > 1.0 ? 1.0 : d));
            }
            if (jget(pbr, "roughnessFactor") != NULL) {
                if (!jnum(jget(pbr, "roughnessFactor"), &d)) {
                    return RE_IMPORT_ERR_MATERIAL;
                }
                dst->roughness = (float)(d < 0.0 ? 0.0 : (d > 1.0 ? 1.0 : d));
            }
            {
                ReImportStatus st = tex_index(pbr, "baseColorTexture",
                                              (uint32_t)t,
                                              &dst->base_color_texture);

                if (st != RE_IMPORT_OK) {
                    return st;
                }
                st = tex_index(pbr, "metallicRoughnessTexture",
                               (uint32_t)t,
                               &dst->metallic_roughness_texture);
                if (st != RE_IMPORT_OK) {
                    return st;
                }
            }
        }
        {
            ReImportStatus st = tex_index(src, "normalTexture",
                                          (uint32_t)t, &dst->normal_texture);

            if (st != RE_IMPORT_OK) {
                return st;
            }
            st = tex_index(src, "occlusionTexture", (uint32_t)t,
                           &dst->occlusion_texture);
            if (st != RE_IMPORT_OK) {
                return st;
            }
            st = tex_index(src, "emissiveTexture", (uint32_t)t,
                           &dst->emissive_texture);
            if (st != RE_IMPORT_OK) {
                return st;
            }
        }
        arr = jget(src, "emissiveFactor");
        if (arr != NULL) {
            if (jlen(arr) != 3u) {
                return RE_IMPORT_ERR_MATERIAL;
            }
            for (k = 0u; k < 3u; ++k) {
                if (!jnum(jat(arr, k), &d) || d < 0.0) {
                    return RE_IMPORT_ERR_MATERIAL;
                }
                dst->emissive[k] = (float)d;
            }
        }
    }
    return RE_IMPORT_OK;
}

/* ------------------------------------------------------------------ */
/* Node hierarchy                                                      */
/* ------------------------------------------------------------------ */

typedef struct NodeInfo {
    int32_t parent;
    int32_t head_child;
    int32_t next_sibling;
    uint32_t depth;
} NodeInfo;

static ReImportStatus build_nodes(const Gltf *g, NodeInfo **out_nodes,
                                  size_t *out_count)
{
    size_t n = jlen(g->nodes);
    NodeInfo *info;
    size_t i;
    size_t processed = 0u;

    *out_nodes = NULL;
    *out_count = 0u;
    if (n == 0u) {
        return RE_IMPORT_OK;
    }
    if (n > (1u << 20)) {
        return RE_IMPORT_ERR_COUNT;
    }
    info = (NodeInfo *)calloc(n, sizeof *info);
    if (info == NULL) {
        return RE_IMPORT_ERR_OOM;
    }
    for (i = 0u; i < n; ++i) {
        info[i].parent = -1;
        info[i].head_child = -1;
        info[i].next_sibling = -1;
    }
    for (i = 0u; i < n; ++i) {
        const JVal *node = jat(g->nodes, i);
        const JVal *children = jget(node, "children");
        size_t cn = jlen(children);
        size_t c;

        for (c = 0u; c < cn; ++c) {
            uint64_t ci;

            if (!juint(jat(children, c), &ci) || ci >= (uint64_t)n ||
                ci == (uint64_t)i) {
                free(info);
                return RE_IMPORT_ERR_HIERARCHY;
            }
            if (info[ci].parent != -1) {
                free(info);
                return RE_IMPORT_ERR_HIERARCHY;
            }
            info[ci].parent = (int32_t)i;
            info[ci].next_sibling = info[i].head_child;
            info[i].head_child = (int32_t)ci;
        }
    }
    /* Kahn traversal from roots; depth cap and cycle detection. */
    {
        size_t *queue = (size_t *)malloc(n * sizeof *queue);
        size_t qhead = 0u;
        size_t qtail = 0u;

        if (queue == NULL) {
            free(info);
            return RE_IMPORT_ERR_OOM;
        }
        for (i = 0u; i < n; ++i) {
            if (info[i].parent == -1) {
                info[i].depth = 0u;
                queue[qtail++] = i;
            }
        }
        while (qhead < qtail) {
            size_t idx = queue[qhead++];
            int32_t c = info[idx].head_child;

            ++processed;
            while (c != -1) {
                size_t ci = (size_t)c;

                info[ci].depth = info[idx].depth + 1u;
                if (info[ci].depth > 64u) {
                    free(queue);
                    free(info);
                    return RE_IMPORT_ERR_HIERARCHY;
                }
                queue[qtail++] = ci;
                c = info[ci].next_sibling;
            }
        }
        free(queue);
    }
    if (processed != n) {
        free(info);
        return RE_IMPORT_ERR_HIERARCHY;
    }
    *out_nodes = info;
    *out_count = n;
    return RE_IMPORT_OK;
}

/* Local TRS of a node, with unit scale enforced. */
static ReImportStatus node_local(const JVal *node, ReVec3 *t, ReQuat *q)
{
    const JVal *mat = jget(node, "matrix");
    const JVal *tr = jget(node, "translation");
    const JVal *ro = jget(node, "rotation");
    const JVal *sc = jget(node, "scale");
    double d;

    *t = re_vec3_make(0.0f, 0.0f, 0.0f);
    *q = re_quat_identity();
    if (mat != NULL) {
        double m[16];
        double sx;
        double sy;
        double sz;
        ReMat4 xfm;
        size_t i;

        if (jlen(mat) != 16u) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        for (i = 0u; i < 16u; ++i) {
            if (!jnum(jat(mat, i), &d)) {
                return RE_IMPORT_ERR_HIERARCHY;
            }
            m[i] = d;
        }
        sx = sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
        sy = sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
        sz = sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
        if (fabs(sx - 1.0) > 1e-4 || fabs(sy - 1.0) > 1e-4 ||
            fabs(sz - 1.0) > 1e-4 ||
            fabs(m[3]) > 1e-6 || fabs(m[7]) > 1e-6 ||
            fabs(m[11]) > 1e-6 || fabs(m[15] - 1.0) > 1e-6) {
            return RE_IMPORT_ERR_COORD;
        }
        {
            double r00 = m[0], r10 = m[1], r20 = m[2];
            double r01 = m[4], r11 = m[5], r21 = m[6];
            double r02 = m[8], r12 = m[9], r22 = m[10];
            double trace = r00 + r11 + r22;
            double s;
            double qx;
            double qy;
            double qz;
            double qw;

            if (trace > 0.0) {
                s = sqrt(trace + 1.0) * 2.0;
                qw = 0.25 * s;
                qx = (r21 - r12) / s;
                qy = (r02 - r20) / s;
                qz = (r10 - r01) / s;
            } else if (r00 > r11 && r00 > r22) {
                s = sqrt(1.0 + r00 - r11 - r22) * 2.0;
                qw = (r21 - r12) / s;
                qx = 0.25 * s;
                qy = (r01 + r10) / s;
                qz = (r02 + r20) / s;
            } else if (r11 > r22) {
                s = sqrt(1.0 + r11 - r00 - r22) * 2.0;
                qw = (r02 - r20) / s;
                qx = (r01 + r10) / s;
                qy = 0.25 * s;
                qz = (r12 + r21) / s;
            } else {
                s = sqrt(1.0 + r22 - r00 - r11) * 2.0;
                qw = (r10 - r01) / s;
                qx = (r02 + r20) / s;
                qy = (r12 + r21) / s;
                qz = 0.25 * s;
            }
            q->x = (float)qx;
            q->y = (float)qy;
            q->z = (float)qz;
            q->w = (float)qw;
        }
        t->x = (float)m[12];
        t->y = (float)m[13];
        t->z = (float)m[14];
        (void)xfm;
        return RE_IMPORT_OK;
    }
    if (tr != NULL) {
        if (jlen(tr) != 3u) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        if (!jnum(jat(tr, 0), &d)) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        t->x = (float)d;
        if (!jnum(jat(tr, 1), &d)) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        t->y = (float)d;
        if (!jnum(jat(tr, 2), &d)) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        t->z = (float)d;
    }
    if (ro != NULL) {
        if (jlen(ro) != 4u) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        if (!jnum(jat(ro, 0), &d)) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        q->x = (float)d;
        if (!jnum(jat(ro, 1), &d)) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        q->y = (float)d;
        if (!jnum(jat(ro, 2), &d)) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        q->z = (float)d;
        if (!jnum(jat(ro, 3), &d)) {
            return RE_IMPORT_ERR_HIERARCHY;
        }
        q->w = (float)d;
        *q = re_quat_normalize(*q);
    }
    if (sc != NULL) {
        double sx;
        double sy;
        double sz;

        if (jlen(sc) != 3u || !jnum(jat(sc, 0), &sx) ||
            !jnum(jat(sc, 1), &sy) || !jnum(jat(sc, 2), &sz)) {
            return RE_IMPORT_ERR_COORD;
        }
        if (fabs(sx - 1.0) > 1e-4 || fabs(sy - 1.0) > 1e-4 ||
            fabs(sz - 1.0) > 1e-4) {
            return RE_IMPORT_ERR_COORD;
        }
    }
    return RE_IMPORT_OK;
}

/* ------------------------------------------------------------------ */
/* Skeleton                                                            */
/* ------------------------------------------------------------------ */

typedef struct SkinInfo {
    bool present;
    uint32_t bone_count;
    int32_t *bone_of_node; /* N entries, -1 if not a joint */
    uint32_t *node_of_bone; /* joint node per bone (old joint order) */
    uint32_t *bone_of_joint; /* maps skin joint order -> bone index */
} SkinInfo;

static void skin_free(SkinInfo *s)
{
    free(s->bone_of_node);
    free(s->node_of_bone);
    free(s->bone_of_joint);
    memset(s, 0, sizeof *s);
}

static ReImportStatus build_skeleton(const Gltf *g, const NodeInfo *nodes,
                                     size_t node_count, ReImportedAsset *a,
                                     SkinInfo *skin)
{
    const JVal *skins = g->skins;
    size_t ns = jlen(skins);
    size_t found = 0u;
    uint64_t skin_index = 0u;
    const JVal *skin_obj;
    const JVal *joints;
    size_t b;
    size_t i;

    memset(skin, 0, sizeof *skin);
    if (node_count == 0u || ns == 0u) {
        skin->bone_of_node = NULL;
        return RE_IMPORT_OK;
    }
    for (i = 0u; i < node_count; ++i) {
        const JVal *nd = jat(g->nodes, i);

        if (jget(nd, "skin") != NULL) {
            if (!juint(jget(nd, "skin"), &skin_index) ||
                skin_index >= (uint64_t)ns) {
                return RE_IMPORT_ERR_JOINT;
            }
            ++found;
        }
    }
    if (found == 0u) {
        return RE_IMPORT_OK; /* rigid meshes are legal */
    }
    if (found > 1u) {
        return RE_IMPORT_ERR_JOINT; /* one character skin per asset */
    }
    skin_obj = jat(skins, (size_t)skin_index);
    joints = jget(skin_obj, "joints");
    b = jlen(joints);
    if (b == 0u || b > RE_ANIM_MAX_BONES) {
        return RE_IMPORT_ERR_JOINT;
    }
    skin->present = true;
    skin->bone_count = (uint32_t)b;
    skin->bone_of_node = (int32_t *)malloc(node_count * sizeof(int32_t));
    skin->node_of_bone = (uint32_t *)malloc(b * sizeof(uint32_t));
    skin->bone_of_joint = (uint32_t *)malloc(b * sizeof(uint32_t));
    if (skin->bone_of_node == NULL || skin->node_of_bone == NULL ||
        skin->bone_of_joint == NULL) {
        skin_free(skin);
        return RE_IMPORT_ERR_OOM;
    }
    for (i = 0u; i < node_count; ++i) {
        skin->bone_of_node[i] = -1;
    }
    for (i = 0u; i < b; ++i) {
        uint64_t ni;

        if (!juint(jat(joints, i), &ni) || ni >= (uint64_t)node_count) {
            skin_free(skin);
            return RE_IMPORT_ERR_JOINT;
        }
        if (skin->bone_of_node[ni] != -1) {
            skin_free(skin);
            return RE_IMPORT_ERR_JOINT;
        }
        skin->node_of_bone[i] = (uint32_t)ni;
        skin->bone_of_node[ni] = (int32_t)i;
    }
    {
        int32_t *jparent = (int32_t *)malloc(b * sizeof(int32_t));
        bool *placed = (bool *)calloc(b, sizeof(bool));
        uint32_t next = 0u;
        uint32_t root_seen = 0u;

        if (jparent == NULL || placed == NULL) {
            free(jparent);
            free(placed);
            skin_free(skin);
            return RE_IMPORT_ERR_OOM;
        }
        for (i = 0u; i < b; ++i) {
            int32_t p = nodes[skin->node_of_bone[i]].parent;

            jparent[i] = -1;
            while (p != -1) {
                if (skin->bone_of_node[p] != -1) {
                    jparent[i] = skin->bone_of_node[p];
                    break;
                }
                p = nodes[p].parent;
            }
            if (jparent[i] == -1) {
                ++root_seen;
            }
        }
        if (root_seen != 1u) {
            free(jparent);
            free(placed);
            skin_free(skin);
            return RE_IMPORT_ERR_HIERARCHY;
        }
        while (next < b) {
            bool progress = false;

            for (i = 0u; i < b; ++i) {
                if (!placed[i] &&
                    (jparent[i] == -1 ||
                     placed[(size_t)jparent[i]])) {
                    ReVec3 t;
                    ReQuat q;
                    ReImportStatus st = node_local(
                        jat(g->nodes, skin->node_of_bone[i]), &t, &q);
                    ReAnimBone *bone;

                    if (st != RE_IMPORT_OK) {
                        free(jparent);
                        free(placed);
                        skin_free(skin);
                        return st;
                    }
                    skin->bone_of_joint[i] = next;
                    bone = &a->skeleton.bones[next];
                    bone->parent = (jparent[i] == -1)
                                       ? -1
                                       : (int32_t)skin->bone_of_joint[
                                             (size_t)jparent[i]];
                    ri_rotate_vec(&t, g->rotate);
                    bone->bind_translation = t;
                    bone->bind_rotation = ri_frame_quat(q, g->rotate);
                    bone->limit_axis = re_vec3_make(0.0f, 1.0f, 0.0f);
                    bone->limit_lo = 0.0f;
                    bone->limit_hi = 0.0f;
                    bone->has_limit = false;
                    ++next;
                    placed[i] = true;
                    progress = true;
                }
            }
            if (!progress) {
                free(jparent);
                free(placed);
                skin_free(skin);
                return RE_IMPORT_ERR_HIERARCHY;
            }
        }
        free(jparent);
        free(placed);
    }
    a->skeleton.bone_count = (uint32_t)b;
    a->has_skeleton = true;
    /* inverseBindMatrices is mandatory and its count must equal B. */
    {
        const JVal *ib = jget(skin_obj, "inverseBindMatrices");
        uint64_t ibi;
        GAcc acc;
        ReImportStatus st;

        if (ib == NULL || !juint(ib, &ibi) ||
            ibi >= (uint64_t)jlen(g->accessors)) {
            skin_free(skin);
            return RE_IMPORT_ERR_JOINT;
        }
        st = acc_get(g, jat(g->accessors, (size_t)ibi), true, &acc);
        if (st != RE_IMPORT_OK || acc.comp_type != 5126u ||
            acc.comp_count != 16u || acc.count != b) {
            skin_free(skin);
            return RE_IMPORT_ERR_JOINT;
        }
        for (i = 0u; i < b; ++i) {
            size_t c;

            for (c = 0u; c < 16u; ++c) {
                if (!ri_finite(acc_read(&acc, i, (uint32_t)c))) {
                    skin_free(skin);
                    return RE_IMPORT_ERR_JOINT;
                }
            }
        }
    }
    if (!re_anim_skeleton_validate(&a->skeleton)) {
        skin_free(skin);
        return RE_IMPORT_ERR_HIERARCHY;
    }
    /* The supplied inverse bind must agree with the bind skeleton. */
    {
        const JVal *ib = jget(skin_obj, "inverseBindMatrices");
        uint64_t ibi;
        GAcc acc;
        ReImportStatus st;

        if (ib == NULL || !juint(ib, &ibi)) {
            skin_free(skin);
            return RE_IMPORT_ERR_JOINT;
        }
        st = acc_get(g, jat(g->accessors, (size_t)ibi), true, &acc);
        if (st != RE_IMPORT_OK) {
            skin_free(skin);
            return RE_IMPORT_ERR_JOINT;
        }
        for (i = 0u; i < b; ++i) {
            uint32_t nb = skin->bone_of_joint[i];
            size_t c;

            for (c = 0u; c < 4u; ++c) {
                const ReVec4 col = a->skeleton.inverse_bind[nb].col[c];

                if (fabs(acc_read(&acc, i, (uint32_t)(c * 4u + 0u)) -
                         (double)col.x) > 2e-3 ||
                    fabs(acc_read(&acc, i, (uint32_t)(c * 4u + 1u)) -
                         (double)col.y) > 2e-3 ||
                    fabs(acc_read(&acc, i, (uint32_t)(c * 4u + 2u)) -
                         (double)col.z) > 2e-3 ||
                    fabs(acc_read(&acc, i, (uint32_t)(c * 4u + 3u)) -
                         (double)col.w) > 2e-3) {
                    skin_free(skin);
                    return RE_IMPORT_ERR_JOINT;
                }
            }
        }
    }
    return RE_IMPORT_OK;
}

/* ------------------------------------------------------------------ */
/* Mesh primitives                                                     */
/* ------------------------------------------------------------------ */

typedef struct TVertices {
    ReCharacterVertex *data;
    size_t count;
    size_t cap;
    bool *has_normal;
} TVertices;

typedef struct TIndices {
    uint32_t *data;
    size_t count;
    size_t cap;
} TIndices;

static ReImportStatus vpush(TVertices *v, ReCharacterVertex x, bool has_n)
{
    if (v->count == v->cap) {
        size_t ncap = v->cap == 0u ? 256u : v->cap * 2u;
        ReCharacterVertex *nv;
        bool *hn;

        if (ncap > RE_CHARACTER_MAX_VERTICES ||
            v->count >= RE_CHARACTER_MAX_VERTICES) {
            return RE_IMPORT_ERR_COUNT;
        }
        nv = (ReCharacterVertex *)realloc(v->data, ncap * sizeof *nv);
        if (nv == NULL) {
            return RE_IMPORT_ERR_OOM;
        }
        v->data = nv;
        hn = (bool *)realloc(v->has_normal, ncap * sizeof *hn);
        if (hn == NULL) {
            return RE_IMPORT_ERR_OOM;
        }
        v->has_normal = hn;
        v->cap = ncap;
    }
    v->data[v->count] = x;
    v->has_normal[v->count] = has_n;
    ++v->count;
    return RE_IMPORT_OK;
}

static ReImportStatus ipush(TIndices *idx, uint32_t x)
{
    if (idx->count == idx->cap) {
        size_t ncap = idx->cap == 0u ? 768u : idx->cap * 2u;
        uint32_t *ni;

        if (ncap > RE_CHARACTER_MAX_INDICES ||
            idx->count >= RE_CHARACTER_MAX_INDICES) {
            return RE_IMPORT_ERR_COUNT;
        }
        ni = (uint32_t *)realloc(idx->data, ncap * sizeof *ni);
        if (ni == NULL) {
            return RE_IMPORT_ERR_OOM;
        }
        idx->data = ni;
        idx->cap = ncap;
    }
    idx->data[idx->count++] = x;
    return RE_IMPORT_OK;
}

static bool weight_q(double w, uint32_t *q)
{
    double s;

    if (!ri_finite(w) || w < 0.0 || w > 1.0) {
        return false;
    }
    s = nearbyint(w * RI_Q20);
    if (s < 0.0) {
        s = 0.0;
    }
    if (s > RI_Q20) {
        s = RI_Q20;
    }
    *q = (uint32_t)s;
    return true;
}

static ReImportStatus read_vertex(const Gltf *g, const JVal *prim,
                                  size_t vertex_index, size_t pos_count,
                                  const GAcc *pos, const GAcc *nrm,
                                  const GAcc *uv, const GAcc *jnt,
                                  const GAcc *wgt, uint32_t bone_count,
                                  ReCharacterVertex *out, bool *has_n)
{
    uint32_t k;
    uint32_t q[4] = {0u, 0u, 0u, 0u};
    uint32_t jt[4] = {0u, 0u, 0u, 0u};
    uint64_t qsum = 0u;
    ReVec3 p;
    ReVec3 n;

    (void)prim;
    if (vertex_index >= pos_count) {
        return RE_IMPORT_ERR_INDEX_RANGE;
    }
    p = re_vec3_make((float)acc_read(pos, vertex_index, 0u),
                     (float)acc_read(pos, vertex_index, 1u),
                     (float)acc_read(pos, vertex_index, 2u));
    if (!ri_vec_finite(p)) {
        return RE_IMPORT_ERR_COORD;
    }
    ri_rotate_vec(&p, g->rotate);
    if (!ri_coord_ok(p)) {
        return RE_IMPORT_ERR_COORD_RANGE;
    }
    *has_n = (nrm != NULL);
    if (nrm != NULL) {
        n = re_vec3_make((float)acc_read(nrm, vertex_index, 0u),
                         (float)acc_read(nrm, vertex_index, 1u),
                         (float)acc_read(nrm, vertex_index, 2u));
        if (!ri_vec_finite(n)) {
            return RE_IMPORT_ERR_COORD;
        }
        ri_rotate_vec(&n, g->rotate);
        n = re_vec3_normalize(n);
    } else {
        n = re_vec3_make(0.0f, 0.0f, 0.0f);
    }
    memset(out, 0, sizeof *out);
    out->position = p;
    out->normal = n;
    if (uv != NULL) {
        float u = (float)acc_read(uv, vertex_index, 0u);
        float v = (float)acc_read(uv, vertex_index, 1u);

        if (!isfinite(u) || !isfinite(v)) {
            return RE_IMPORT_ERR_UV;
        }
        out->uv[0] = u;
        out->uv[1] = v;
    }
    if (jnt != NULL) {
        for (k = 0u; k < 4u; ++k) {
            if (!acc_uint(jnt, vertex_index, k, &jt[k])) {
                return RE_IMPORT_ERR_JOINT;
            }
        }
    }
    if (wgt != NULL) {
        for (k = 0u; k < 4u; ++k) {
            double w = acc_read_norm(wgt, vertex_index, k);

            if (!weight_q(w, &q[k])) {
                return RE_IMPORT_ERR_WEIGHT;
            }
            qsum += q[k];
        }
    }
    if (wgt == NULL || qsum == 0u) {
        for (k = 0u; k < 4u; ++k) {
            out->joint[k] = 0u;
            out->weight[k] = 0.0f;
        }
        return RE_IMPORT_OK;
    }
    if (qsum != 1048576u) {
        return RE_IMPORT_ERR_WEIGHT;
    }
    for (k = 0u; k < 4u; ++k) {
        if (jt[k] >= bone_count) {
            return RE_IMPORT_ERR_JOINT;
        }
        out->joint[k] = (uint16_t)jt[k];
        out->weight[k] = (float)q[k] / 1048576.0f;
    }
    return RE_IMPORT_OK;
}

static ReImportStatus append_primitive(const Gltf *g, const JVal *prim,
                                       size_t mesh_index, TVertices *verts,
                                       TIndices *indices, ReSubmesh *submesh,
                                       uint32_t bone_count)
{
    const JVal *attrs = jget(prim, "attributes");
    const JVal *acc_idx;
    GAcc pos;
    GAcc nrm;
    GAcc uv;
    GAcc jnt;
    GAcc wgt;
    bool have_nrm = false;
    bool have_uv = false;
    bool have_jnt = false;
    bool have_wgt = false;
    uint64_t mode = 4u;
    uint64_t material = 0u;
    uint64_t index_count = 0u;
    uint32_t base;
    ReImportStatus st;
    size_t k;
    (void)mesh_index;

    if (attrs == NULL) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (jget(prim, "mode") != NULL &&
        (!juint(jget(prim, "mode"), &mode) || mode != 4u)) {
        return RE_IMPORT_ERR_NOT_TRIANGLES;
    }
    if (jget(prim, "material") != NULL &&
        !juint(jget(prim, "material"), &material)) {
        return RE_IMPORT_ERR_MATERIAL;
    }
    if (jget(attrs, "POSITION") == NULL ||
        !juint(jget(attrs, "POSITION"), &index_count)) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    st = acc_get(g, jat(g->accessors, (size_t)index_count), false, &pos);
    if (st != RE_IMPORT_OK) {
        return st;
    }
    if (pos.comp_type != 5126u || pos.comp_count != 3u) {
        return RE_IMPORT_ERR_ACCESSOR;
    }
    if (jget(attrs, "NORMAL") != NULL) {
        if (!juint(jget(attrs, "NORMAL"), &index_count)) {
            return RE_IMPORT_ERR_ACCESSOR;
        }
        st = acc_get(g, jat(g->accessors, (size_t)index_count), false, &nrm);
        if (st != RE_IMPORT_OK || nrm.comp_type != 5126u ||
            nrm.comp_count != 3u || nrm.count != pos.count) {
            return st == RE_IMPORT_OK ? RE_IMPORT_ERR_ACCESSOR : st;
        }
        have_nrm = true;
    }
    if (jget(attrs, "TEXCOORD_0") != NULL) {
        if (!juint(jget(attrs, "TEXCOORD_0"), &index_count)) {
            return RE_IMPORT_ERR_ACCESSOR;
        }
        st = acc_get(g, jat(g->accessors, (size_t)index_count), false, &uv);
        if (st != RE_IMPORT_OK || uv.comp_type != 5126u ||
            uv.comp_count != 2u || uv.count != pos.count) {
            return st == RE_IMPORT_OK ? RE_IMPORT_ERR_ACCESSOR : st;
        }
        have_uv = true;
    }
    if (jget(attrs, "JOINTS_0") != NULL) {
        if (!juint(jget(attrs, "JOINTS_0"), &index_count)) {
            return RE_IMPORT_ERR_JOINT;
        }
        st = acc_get(g, jat(g->accessors, (size_t)index_count), false, &jnt);
        if (st != RE_IMPORT_OK || jnt.comp_type == 5126u ||
            jnt.comp_type == 5120u || jnt.comp_type == 5122u ||
            jnt.comp_count != 4u || jnt.count != pos.count) {
            return st == RE_IMPORT_OK ? RE_IMPORT_ERR_JOINT : st;
        }
        have_jnt = true;
    }
    if (jget(attrs, "WEIGHTS_0") != NULL) {
        if (!juint(jget(attrs, "WEIGHTS_0"), &index_count)) {
            return RE_IMPORT_ERR_WEIGHT;
        }
        st = acc_get(g, jat(g->accessors, (size_t)index_count), false, &wgt);
        if (st != RE_IMPORT_OK || wgt.comp_count != 4u ||
            wgt.count != pos.count) {
            return st == RE_IMPORT_OK ? RE_IMPORT_ERR_WEIGHT : st;
        }
        have_wgt = true;
    }
    if (bone_count == 0u && have_wgt) {
        /* Weights without a skin cannot be expressed. */
        return RE_IMPORT_ERR_JOINT;
    }
    if (submesh->index_count != 0u) {
        return RE_IMPORT_ERR_BOUNDS;
    }
    base = (uint32_t)verts->count;
    if ((size_t)base + pos.count > RE_CHARACTER_MAX_VERTICES) {
        return RE_IMPORT_ERR_COUNT;
    }
    for (k = 0u; k < pos.count; ++k) {
        ReCharacterVertex v;
        bool hn = false;

        st = read_vertex(g, prim, k, pos.count, &pos,
                         have_nrm ? &nrm : NULL, have_uv ? &uv : NULL,
                         have_jnt ? &jnt : NULL, have_wgt ? &wgt : NULL,
                         bone_count, &v, &hn);
        if (st != RE_IMPORT_OK) {
            return st;
        }
        st = vpush(verts, v, hn);
        if (st != RE_IMPORT_OK) {
            return st;
        }
    }
    submesh->first_index = (uint32_t)indices->count;
    submesh->material = (uint32_t)material;
    acc_idx = jget(prim, "indices");
    if (acc_idx != NULL) {
        GAcc ia;
        uint64_t ii;

        if (!juint(acc_idx, &ii)) {
            return RE_IMPORT_ERR_ACCESSOR;
        }
        st = acc_get(g, jat(g->accessors, (size_t)ii), false, &ia);
        if (st != RE_IMPORT_OK || ia.comp_count != 1u ||
            ia.comp_type == 5126u || ia.comp_type == 5120u ||
            ia.comp_type == 5122u) {
            return st == RE_IMPORT_OK ? RE_IMPORT_ERR_ACCESSOR : st;
        }
        index_count = ia.count;
        if (index_count == 0u || (index_count % 3u) != 0u) {
            return RE_IMPORT_ERR_NOT_TRIANGLES;
        }
        for (k = 0u; k < (size_t)index_count; ++k) {
            uint32_t local;

            if (!acc_uint(&ia, k, 0u, &local) ||
                (size_t)local >= pos.count) {
                return RE_IMPORT_ERR_INDEX_RANGE;
            }
            st = ipush(indices, base + local);
            if (st != RE_IMPORT_OK) {
                return st;
            }
        }
    } else {
        size_t n = pos.count;

        if (n == 0u || (n % 3u) != 0u) {
            return RE_IMPORT_ERR_NOT_TRIANGLES;
        }
        for (k = 0u; k < n; ++k) {
            st = ipush(indices, base + (uint32_t)k);
            if (st != RE_IMPORT_OK) {
                return st;
            }
        }
    }
    submesh->index_count = (uint32_t)indices->count - submesh->first_index;
    if (submesh->index_count == 0u) {
        return RE_IMPORT_ERR_COUNT;
    }
    return RE_IMPORT_OK;
}

static ReImportStatus build_mesh(const Gltf *g, TVertices *verts,
                                 TIndices *indices, ReImportedAsset *a)
{
    size_t nm = jlen(g->meshes);
    size_t mi;
    uint32_t sub_count = 0u;
    ReSubmesh temp[RE_CHARACTER_MAX_SUBMESHES];
    ReImportStatus st;

    memset(verts, 0, sizeof *verts);
    memset(indices, 0, sizeof *indices);
    memset(temp, 0, sizeof temp);
    if (nm == 0u) {
        return RE_IMPORT_ERR_COUNT;
    }
    for (mi = 0u; mi < nm; ++mi) {
        const JVal *mesh = jat(g->meshes, mi);
        const JVal *prims = jget(mesh, "primitives");
        size_t np = jlen(prims);
        size_t pi;

        if (np == 0u) {
            return RE_IMPORT_ERR_COUNT;
        }
        for (pi = 0u; pi < np; ++pi) {
            if (sub_count >= RE_CHARACTER_MAX_SUBMESHES) {
                return RE_IMPORT_ERR_COUNT;
            }
            st = append_primitive(g, jat(prims, pi), mi, verts, indices,
                                   &temp[sub_count],
                                   a->has_skeleton ? a->skeleton.bone_count
                                                   : 0u);
            if (st != RE_IMPORT_OK) {
                return st;
            }
            ++sub_count;
        }
    }
    a->submeshes = (ReSubmesh *)malloc((size_t)sub_count * sizeof *a->submeshes);
    if (a->submeshes == NULL) {
        return RE_IMPORT_ERR_OOM;
    }
    memcpy(a->submeshes, temp, (size_t)sub_count * sizeof temp[0]);
    a->mesh.vertices = verts->data;
    a->mesh.indices = indices->data;
    a->mesh.submeshes = a->submeshes;
    a->mesh.vertex_count = (uint32_t)verts->count;
    a->mesh.index_count = (uint32_t)indices->count;
    a->mesh.submesh_count = sub_count;
    return RE_IMPORT_OK;
}

static void finish_normals(TVertices *verts, const TIndices *indices)
{
    size_t t;

    for (t = 0u; t + 2u < indices->count; t += 3u) {
        uint32_t ia = indices->data[t];
        uint32_t ib = indices->data[t + 1u];
        uint32_t ic = indices->data[t + 2u];
        ReVec3 pa = verts->data[ia].position;
        ReVec3 pb = verts->data[ib].position;
        ReVec3 pc = verts->data[ic].position;
        ReVec3 fn = re_vec3_cross(re_vec3_sub(pb, pa),
                                  re_vec3_sub(pc, pa));
        uint32_t ids[3];
        size_t k;

        ids[0] = ia;
        ids[1] = ib;
        ids[2] = ic;
        for (k = 0u; k < 3u; ++k) {
            uint32_t id = ids[k];

            if (!verts->has_normal[id]) {
                verts->data[id].normal = re_vec3_add(
                    verts->data[id].normal, fn);
            }
        }
    }
    for (t = 0u; t < verts->count; ++t) {
        if (!verts->has_normal[t]) {
            ReVec3 n = re_vec3_normalize(verts->data[t].normal);

            if (n.x == 0.0f && n.y == 0.0f && n.z == 0.0f) {
                n = re_vec3_make(0.0f, 1.0f, 0.0f);
            }
            verts->data[t].normal = n;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Animations                                                          */
/* ------------------------------------------------------------------ */

typedef struct Track {
    bool present;
    bool step;
    bool constant;
    size_t count;
    float *times;
    float *vals;
} Track;

typedef struct BoneTracks {
    Track t;
    Track r;
    Track s;
} BoneTracks;

static void track_free(Track *t)
{
    free(t->times);
    free(t->vals);
    memset(t, 0, sizeof *t);
}

static void tracks_free(BoneTracks *tr, uint32_t bones)
{
    uint32_t b;

    for (b = 0u; b < bones; ++b) {
        track_free(&tr[b].t);
        track_free(&tr[b].r);
        track_free(&tr[b].s);
    }
}

static ReImportStatus read_times(const Gltf *g, const JVal *sampler,
                                 GAcc *out)
{
    uint64_t ai;
    ReImportStatus st;

    if (!juint(jget(sampler, "input"), &ai)) {
        return RE_IMPORT_ERR_ANIM;
    }
    st = acc_get(g, jat(g->accessors, (size_t)ai), false, out);
    if (st != RE_IMPORT_OK || out->comp_type != 5126u ||
        out->comp_count != 1u) {
        return RE_IMPORT_ERR_ANIM;
    }
    return RE_IMPORT_OK;
}

static ReImportStatus read_track(const Gltf *g, const JVal *sampler,
                                 uint32_t path, Track *tr, uint32_t bone,
                                 const ReAnimSkeleton *skel)
{
    GAcc in;
    GAcc out;
    uint64_t oi;
    ReImportStatus st;
    size_t k;

    st = read_times(g, sampler, &in);
    if (st != RE_IMPORT_OK) {
        return st;
    }
    if (in.count > RE_ANIM_MAX_KEYS) {
        return RE_IMPORT_ERR_ANIM;
    }
    if (!juint(jget(sampler, "output"), &oi)) {
        return RE_IMPORT_ERR_ANIM;
    }
    st = acc_get(g, jat(g->accessors, (size_t)oi), true, &out);
    if (st != RE_IMPORT_OK || out.comp_type != 5126u) {
        return RE_IMPORT_ERR_ANIM;
    }
    if ((path == 1u && out.comp_count != 4u) ||
        (path != 1u && out.comp_count != 3u) ||
        out.count != in.count) {
        return RE_IMPORT_ERR_ANIM;
    }
    tr->step = jstr_eq(jget(sampler, "interpolation"), "STEP");
    if (jget(sampler, "interpolation") != NULL && !tr->step &&
        !jstr_eq(jget(sampler, "interpolation"), "LINEAR")) {
        return RE_IMPORT_ERR_ANIM;
    }
    tr->constant = (in.count == 1u);
    if (tr->constant && path == 1u && bone < skel->bone_count) {
        /* fine: one key */
    }
    tr->times = (float *)malloc(in.count * sizeof *tr->times);
    tr->vals = (float *)malloc(in.count * 4u * sizeof *tr->vals);
    if (tr->times == NULL || tr->vals == NULL) {
        return RE_IMPORT_ERR_OOM;
    }
    tr->count = in.count;
    tr->present = true;
    for (k = 0u; k < in.count; ++k) {
        double t = acc_read(&in, k, 0u);
        float tf;

        if (!ri_finite(t) || t < 0.0 || t > (double)RE_ANIM_CAP) {
            return RE_IMPORT_ERR_ANIM;
        }
        tf = (float)t;
        if (k > 0u && !(tr->times[k - 1u] < tf)) {
            return RE_IMPORT_ERR_ANIM;
        }
        tr->times[k] = tf;
        if (path == 1u) {
            ReQuat q;

            q.x = (float)acc_read(&out, k, 0u);
            q.y = (float)acc_read(&out, k, 1u);
            q.z = (float)acc_read(&out, k, 2u);
            q.w = (float)acc_read(&out, k, 3u);
            if (!ri_quat_finite(q)) {
                return RE_IMPORT_ERR_ANIM;
            }
            q = re_quat_normalize(q);
            tr->vals[k * 4u + 0u] = q.x;
            tr->vals[k * 4u + 1u] = q.y;
            tr->vals[k * 4u + 2u] = q.z;
            tr->vals[k * 4u + 3u] = q.w;
        } else {
            float a = (float)acc_read(&out, k, 0u);
            float b = (float)acc_read(&out, k, 1u);
            float c = (float)acc_read(&out, k, 2u);

            if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
                return RE_IMPORT_ERR_ANIM;
            }
            if (path == 2u &&
                (fabsf(a - 1.0f) > 1e-4f || fabsf(b - 1.0f) > 1e-4f ||
                 fabsf(c - 1.0f) > 1e-4f)) {
                return RE_IMPORT_ERR_COORD; /* scale dropped by ABI */
            }
            tr->vals[k * 4u + 0u] = a;
            tr->vals[k * 4u + 1u] = b;
            tr->vals[k * 4u + 2u] = c;
            tr->vals[k * 4u + 3u] = 0.0f;
        }
    }
    return RE_IMPORT_OK;
}

static ReImportStatus sample_track(const Track *tr, float t, float *out,
                                   uint32_t comps)
{
    size_t k;

    if (!tr->present || tr->count == 0u) {
        return RE_IMPORT_ERR_ANIM;
    }
    if (tr->count == 1u || t <= tr->times[0]) {
        memcpy(out, &tr->vals[0], (size_t)comps * sizeof *out);
        return RE_IMPORT_OK;
    }
    if (t >= tr->times[tr->count - 1u]) {
        memcpy(out, &tr->vals[(tr->count - 1u) * 4u],
               (size_t)comps * sizeof *out);
        return RE_IMPORT_OK;
    }
    k = 0u;
    while (k + 1u < tr->count && tr->times[k + 1u] <= t) {
        ++k;
    }
    if (k + 1u >= tr->count) {
        memcpy(out, &tr->vals[k * 4u], (size_t)comps * sizeof *out);
        return RE_IMPORT_OK;
    }
    {
        float t0 = tr->times[k];
        float t1 = tr->times[k + 1u];
        float phase = (t - t0) / (t1 - t0);
        const float *a = &tr->vals[k * 4u];
        const float *b = &tr->vals[(k + 1u) * 4u];

        if (tr->step) {
            memcpy(out, a, (size_t)comps * sizeof *out);
        } else if (comps == 4u) {
            ReQuat qa;
            ReQuat qb;
            ReQuat q;

            qa.x = a[0]; qa.y = a[1]; qa.z = a[2]; qa.w = a[3];
            qb.x = b[0]; qb.y = b[1]; qb.z = b[2]; qb.w = b[3];
            q = re_quat_slerp(qa, qb, phase);
            out[0] = q.x; out[1] = q.y; out[2] = q.z; out[3] = q.w;
        } else {
            uint32_t c;

            for (c = 0u; c < comps; ++c) {
                out[c] = a[c] + (b[c] - a[c]) * phase;
            }
        }
    }
    return RE_IMPORT_OK;
}

static ReImportStatus build_clip(const Gltf *g, const JVal *anim,
                                 const SkinInfo *skin, uint32_t bone_count,
                                 const ReAnimSkeleton *skel, ReAnimClip *clip)
{
    const JVal *channels = jget(anim, "channels");
    const JVal *samplers = jget(anim, "samplers");
    size_t nc = jlen(channels);
    size_t i;
    BoneTracks *tracks;
    ReImportStatus st = RE_IMPORT_OK;

    memset(clip, 0, sizeof *clip);
    clip->looping = false;
    if (nc == 0u || bone_count == 0u) {
        return RE_IMPORT_ERR_ANIM;
    }
    tracks = (BoneTracks *)calloc(bone_count, sizeof *tracks);
    if (tracks == NULL) {
        return RE_IMPORT_ERR_OOM;
    }
    for (i = 0u; i < nc; ++i) {
        const JVal *ch = jat(channels, i);
        const JVal *target = jget(ch, "target");
        const JVal *path = jget(target, "path");
        uint64_t ni;
        uint64_t si;
        int32_t node;
        int32_t bone;
        uint32_t kind;
        Track *tr;

        if (!juint(jget(target, "node"), &ni) ||
            ni >= (uint64_t)jlen(g->nodes)) {
            st = RE_IMPORT_ERR_ANIM;
            goto done;
        }
        node = skin->bone_of_node[(size_t)ni];
        if (node < 0) {
            st = RE_IMPORT_ERR_ANIM;
            goto done;
        }
        bone = (int32_t)skin->bone_of_joint[(size_t)node];
        if (bone < 0 || (uint32_t)bone >= bone_count) {
            st = RE_IMPORT_ERR_ANIM;
            goto done;
        }
        if (jstr_eq(path, "translation")) {
            kind = 0u;
        } else if (jstr_eq(path, "rotation")) {
            kind = 1u;
        } else if (jstr_eq(path, "scale")) {
            kind = 2u;
        } else {
            st = RE_IMPORT_ERR_ANIM;
            goto done;
        }
        if (!juint(jget(ch, "sampler"), &si) ||
            si >= (uint64_t)jlen(samplers)) {
            st = RE_IMPORT_ERR_ANIM;
            goto done;
        }
        if (kind == 0u) {
            tr = &tracks[(size_t)bone].t;
        } else if (kind == 1u) {
            tr = &tracks[(size_t)bone].r;
        } else {
            tr = &tracks[(size_t)bone].s;
        }
        if (tr->present) {
            st = RE_IMPORT_ERR_ANIM;
            goto done;
        }
        st = read_track(g, jat(samplers, (size_t)si), kind, tr,
                        (uint32_t)bone, skel);
        if (st != RE_IMPORT_OK) {
            goto done;
        }
    }
    {
        uint32_t b;

        for (b = 0u; b < bone_count; ++b) {
            BoneTracks *bt = &tracks[b];
            bool any = bt->t.present || bt->r.present || bt->s.present;
            size_t total = 0u;
            float *union_times;
            size_t ucount = 0u;
            uint32_t k;
            const Track *src[3];
            size_t sc;
            size_t j;

            if (!any) {
                continue;
            }
            src[0] = &bt->t;
            src[1] = &bt->r;
            src[2] = &bt->s;
            for (sc = 0u; sc < 3u; ++sc) {
                if (src[sc]->present) {
                    total += src[sc]->count;
                }
            }
            if (total > RE_ANIM_MAX_KEYS) {
                st = RE_IMPORT_ERR_ANIM;
                goto done;
            }
            union_times = (float *)malloc(total * sizeof *union_times);
            if (union_times == NULL) {
                st = RE_IMPORT_ERR_OOM;
                goto done;
            }
            for (sc = 0u; sc < 3u; ++sc) {
                if (src[sc]->present) {
                    for (j = 0u; j < src[sc]->count; ++j) {
                        float t = src[sc]->times[j];
                        size_t pos = ucount;

                        while (pos > 0u && union_times[pos - 1u] > t) {
                            union_times[pos] = union_times[pos - 1u];
                            --pos;
                        }
                        if (pos > 0u && union_times[pos - 1u] == t) {
                            continue;
                        }
                        union_times[pos] = t;
                        ++ucount;
                    }
                }
            }
            {
                ReAnimKey *keys = (ReAnimKey *)malloc(ucount *
                                                     sizeof *keys);

                if (keys == NULL) {
                    free(union_times);
                    st = RE_IMPORT_ERR_OOM;
                    goto done;
                }
                for (j = 0u; j < ucount; ++j) {
                    float t = union_times[j];
                    float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float rv[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                    const ReAnimBone *bind = &skel->bones[b];
                    ReVec3 tr;
                    ReQuat rq;

                    if (bt->t.present) {
                        st = sample_track(&bt->t, t, tv, 3u);
                        if (st != RE_IMPORT_OK) {
                            free(keys);
                            free(union_times);
                            goto done;
                        }
                        tr = re_vec3_make(tv[0], tv[1], tv[2]);
                    } else {
                        tr = bind->bind_translation;
                    }
                    if (bt->r.present) {
                        st = sample_track(&bt->r, t, rv, 4u);
                        if (st != RE_IMPORT_OK) {
                            free(keys);
                            free(union_times);
                            goto done;
                        }
                        rq.x = rv[0];
                        rq.y = rv[1];
                        rq.z = rv[2];
                        rq.w = rv[3];
                    } else {
                        rq = bind->bind_rotation;
                    }
                    /* Bind is already in engine space; animated locals
                     * are converted before storage. */
                    if (bt->t.present) {
                        ri_rotate_vec(&tr, g->rotate);
                    }
                    if (bt->r.present) {
                        rq = ri_frame_quat(rq, g->rotate);
                    }
                    keys[j].time = t;
                    keys[j].translation = tr;
                    keys[j].rotation = rq;
                }
                clip->channels[clip->channel_count].bone = b;
                clip->channels[clip->channel_count].key_count =
                    (uint32_t)ucount;
                clip->channels[clip->channel_count].constant =
                    (ucount == 1u);
                clip->channels[clip->channel_count].keys = keys;
                ++clip->channel_count;
                (void)k;
            }
            free(union_times);
        }
    }
    if (clip->channel_count == 0u) {
        st = RE_IMPORT_ERR_ANIM;
        goto done;
    }
    if (!re_anim_clip_validate(skel, clip)) {
        st = RE_IMPORT_ERR_ANIM;
        goto done;
    }
done:
    tracks_free(tracks, bone_count);
    free(tracks);
    if (st != RE_IMPORT_OK) {
        uint32_t c;

        for (c = 0u; c < clip->channel_count; ++c) {
            free((void *)clip->channels[c].keys);
        }
        memset(clip, 0, sizeof *clip);
    }
    return st;
}

/* ------------------------------------------------------------------ */
/* glTF metadata                                                       */
/* ------------------------------------------------------------------ */

static bool metadata_object(const JVal *root)
{
    const JVal *asset = jget(root, "asset");
    const JVal *extras = jget(asset, "extras");
    const JVal *meta;
    const JVal *units;
    const JVal *up;
    const JVal *fwd;
    const JVal *source;
    const JVal *consent;

    if (extras == NULL) {
        extras = jget(root, "extras");
    }
    meta = extras;
    if (meta == NULL || meta->type != J_OBJ) {
        return true; /* geometry-only glTF: defaults +Z, rotate */
    }
    units = jget(meta, "units");
    up = jget(meta, "up_axis");
    fwd = jget(meta, "forward_axis");
    if ((units != NULL && !jstr_eq(units, "m")) ||
        (up != NULL && !jstr_eq(up, "+Y"))) {
        return false;
    }
    if (fwd != NULL && !jstr_eq(fwd, "+Z") && !jstr_eq(fwd, "+X")) {
        return false;
    }
    source = jget(meta, "source");
    consent = jget(meta, "actor_consent");
    if (source != NULL && source->type == J_STR && source->len >= 6u &&
        memcmp(source->str, "mocap:", 6u) == 0) {
        if (consent == NULL || consent->type != J_BOOL ||
            !consent->boolean) {
            return false;
        }
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* GLB/glTF orchestration                                              */
/* ------------------------------------------------------------------ */

static ReImportStatus gltf_parse_root(const uint8_t *bytes, size_t n,
                                      Gltf *g, bool *is_json)
{
    size_t json_off = 0u;
    size_t json_len = 0u;
    JParser p;

    memset(g, 0, sizeof *g);
    g->rotate = true;
    *is_json = false;
    if (n >= 12u && ri_rd_u32(bytes) == 0x46546C67u) {
        uint32_t version = ri_rd_u32(bytes + 4u);
        uint64_t declared = (uint64_t)ri_rd_u32(bytes + 8u);
        size_t off = 12u;
        bool have_json = false;

        if (version != 2u || declared > (uint64_t)n) {
            return RE_IMPORT_ERR_BOUNDS;
        }
        n = (size_t)declared;
        while (off < n) {
            uint64_t clen;
            uint32_t ctype;

            if (n - off < 8u) {
                return RE_IMPORT_ERR_BOUNDS;
            }
            clen = (uint64_t)ri_rd_u32(bytes + off);
            ctype = ri_rd_u32(bytes + off + 4u);
            off += 8u;
            if ((clen % 4u) != 0u || clen > (uint64_t)(n - off)) {
                return RE_IMPORT_ERR_BOUNDS;
            }
            if (!have_json) {
                if (ctype != 0x4E4F534Au) {
                    return RE_IMPORT_ERR_BOUNDS;
                }
                have_json = true;
                json_off = off;
                json_len = (size_t)clen;
            } else if (ctype == 0x004E4942u) {
                if (g->bin == NULL) {
                    g->bin = bytes + off;
                    g->bin_len = (size_t)clen;
                }
            }
            off += (size_t)clen;
        }
        if (!have_json) {
            return RE_IMPORT_ERR_BOUNDS;
        }
    } else {
        const uint8_t *q = bytes;

        while ((size_t)(q - bytes) < n &&
               (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) {
            ++q;
        }
        if ((size_t)(q - bytes) >= n || *q != '{') {
            return RE_IMPORT_ERR_BOUNDS;
        }
        json_off = (size_t)(q - bytes);
        json_len = n - json_off;
        *is_json = true;
    }
    p.p = (const char *)bytes + json_off;
    p.end = p.p + json_len;
    p.depth = 0u;
    p.nodes = 0u;
    p.err = 0;
    g->root = jvalue(&p);
    if (g->root == NULL) {
        return p.err == 2 ? RE_IMPORT_ERR_OOM : RE_IMPORT_ERR_BOUNDS;
    }
    jskip(&p);
    if (p.p != p.end || g->root->type != J_OBJ) {
        return RE_IMPORT_ERR_BOUNDS;
    }
    if (!metadata_object(g->root)) {
        return RE_IMPORT_ERR_METADATA;
    }
    {
        const JVal *asset = jget(g->root, "asset");
        const JVal *extras = jget(asset, "extras");
        const JVal *fwd = jget(extras, "forward_axis");

        if (fwd != NULL && jstr_eq(fwd, "+X")) {
            g->rotate = false; /* already converted target asset */
        }
    }
    g->accessors = jget(g->root, "accessors");
    g->buffer_views = jget(g->root, "bufferViews");
    g->meshes = jget(g->root, "meshes");
    g->nodes = jget(g->root, "nodes");
    g->skins = jget(g->root, "skins");
    g->animations = jget(g->root, "animations");
    g->materials = jget(g->root, "materials");
    g->textures = jget(g->root, "textures");
    {
        ReImportStatus st = gltf_buffers(g);

        if (st != RE_IMPORT_OK) {
            return st;
        }
    }
    return RE_IMPORT_OK;
}

static ReImportStatus import_gltf(const uint8_t *bytes, size_t n,
                                  ReImportedAsset *out)
{
    Gltf g;
    ReImportedAsset tmp;
    NodeInfo *nodes = NULL;
    size_t node_count = 0u;
    SkinInfo skin;
    TVertices verts;
    TIndices indices;
    ReImportStatus st;
    bool is_json = false;

    memset(&g, 0, sizeof g);
    memset(&tmp, 0, sizeof tmp);
    memset(&skin, 0, sizeof skin);
    memset(&verts, 0, sizeof verts);
    memset(&indices, 0, sizeof indices);
    st = gltf_parse_root(bytes, n, &g, &is_json);
    if (st != RE_IMPORT_OK) {
        goto fail;
    }
    (void)is_json;
    st = build_nodes(&g, &nodes, &node_count);
    if (st != RE_IMPORT_OK) {
        goto fail;
    }
    st = parse_materials(&g, &tmp);
    if (st != RE_IMPORT_OK) {
        goto fail;
    }
    st = build_skeleton(&g, nodes, node_count, &tmp, &skin);
    if (st != RE_IMPORT_OK) {
        goto fail;
    }
    st = build_mesh(&g, &verts, &indices, &tmp);
    if (st != RE_IMPORT_OK) {
        goto fail;
    }
    if (tmp.material_count == 0u) {
        st = RE_IMPORT_ERR_MATERIAL;
        goto fail;
    }
    {
        uint32_t s;

        for (s = 0u; s < tmp.mesh.submesh_count; ++s) {
            if (tmp.submeshes[s].material >= tmp.material_count) {
                st = RE_IMPORT_ERR_MATERIAL;
                goto fail;
            }
        }
    }
    finish_normals(&verts, &indices);
    {
        size_t na = jlen(g.animations);

        if (na > RE_IMPORT_MAX_CLIPS) {
            st = RE_IMPORT_ERR_COUNT;
            goto fail;
        }
        if (na > 0u) {
            size_t ai;

            if (!tmp.has_skeleton) {
                st = RE_IMPORT_ERR_ANIM;
                goto fail;
            }
            tmp.clips = (ReAnimClip *)calloc(na, sizeof *tmp.clips);
            if (tmp.clips == NULL) {
                st = RE_IMPORT_ERR_OOM;
                goto fail;
            }
            for (ai = 0u; ai < na; ++ai) {
                st = build_clip(&g, jat(g.animations, ai), &skin,
                                tmp.skeleton.bone_count, &tmp.skeleton,
                                &tmp.clips[ai]);
                if (st != RE_IMPORT_OK) {
                    goto fail;
                }
                ++tmp.clip_count;
            }
        }
    }
    tmp.vertices = verts.data;
    tmp.indices = indices.data;
    tmp.mesh.vertices = tmp.vertices;
    tmp.mesh.indices = tmp.indices;
    tmp.mesh.submeshes = tmp.submeshes;
    tmp.state = RI_MAGIC_LIVE;
    *out = tmp;
    free(verts.has_normal);
    free(nodes);
    skin_free(&skin);
    gltf_free(&g);
    return RE_IMPORT_OK;

fail:
    free(verts.data);
    free(verts.has_normal);
    free(indices.data);
    free(nodes);
    skin_free(&skin);
    if (tmp.clips != NULL) {
        uint32_t c;

        for (c = 0u; c < tmp.clip_count; ++c) {
            uint32_t ch;

            for (ch = 0u; ch < tmp.clips[c].channel_count; ++ch) {
                free((void *)tmp.clips[c].channels[ch].keys);
            }
        }
        free(tmp.clips);
    }
    free(tmp.submeshes);
    gltf_free(&g);
    return st;
}

/* ------------------------------------------------------------------ */
/* OBJ                                                                 */
/* ------------------------------------------------------------------ */

typedef struct ObjVec {
    float *data;
    size_t count;
    size_t cap;
} ObjVec;

static bool obj_push3(ObjVec *v, float x, float y, float z)
{
    if (v->count == v->cap) {
        size_t ncap = v->cap == 0u ? 128u : v->cap * 2u;
        float *n = (float *)realloc(v->data, ncap * 3u * sizeof *n);

        if (n == NULL) {
            return false;
        }
        v->data = n;
        v->cap = ncap;
    }
    v->data[v->count * 3u + 0u] = x;
    v->data[v->count * 3u + 1u] = y;
    v->data[v->count * 3u + 2u] = z;
    ++v->count;
    return true;
}

static bool obj_push2(ObjVec *v, float x, float y)
{
    if (v->count == v->cap) {
        size_t ncap = v->cap == 0u ? 128u : v->cap * 2u;
        float *n = (float *)realloc(v->data, ncap * 2u * sizeof *n);

        if (n == NULL) {
            return false;
        }
        v->data = n;
        v->cap = ncap;
    }
    v->data[v->count * 2u + 0u] = x;
    v->data[v->count * 2u + 1u] = y;
    ++v->count;
    return true;
}

static bool obj_token(const char **pp, const char *end, const char **tok,
                      size_t *len)
{
    const char *p = *pp;

    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) {
        ++p;
    }
    if (p >= end) {
        return false;
    }
    *tok = p;
    while (p < end && *p != ' ' && *p != '\t' && *p != '\r' &&
           *p != '\n') {
        ++p;
    }
    *len = (size_t)(p - *pp);
    /* The caller passes the token start; consume through whitespace. */
    *pp = p;
    *len = (size_t)(p - *tok);
    return true;
}

static bool obj_parse_float(const char *tok, size_t len, float *out)
{
    char tmp[64];
    char *endp = NULL;
    double d;

    if (len == 0u || len >= sizeof tmp) {
        return false;
    }
    memcpy(tmp, tok, len);
    tmp[len] = '\0';
    d = strtod(tmp, &endp);
    if (endp == NULL || *endp != '\0' || !ri_finite(d)) {
        return false;
    }
    *out = (float)d;
    return true;
}

static bool obj_parse_long(const char *tok, size_t len, long *out)
{
    char tmp[32];
    char *endp = NULL;
    long v;

    if (len == 0u || len >= sizeof tmp) {
        return false;
    }
    memcpy(tmp, tok, len);
    tmp[len] = '\0';
    v = strtol(tmp, &endp, 10);
    if (endp == NULL || *endp != '\0') {
        return false;
    }
    *out = v;
    return true;
}

static long obj_index(long v, size_t count)
{
    if (v > 0) {
        return v - 1;
    }
    if (v < 0) {
        return (long)count + v;
    }
    return -1;
}

/* Parses one face corner "v", "v/vt", "v//vn", "v/vt/vn". */
static bool obj_corner(const char *tok, size_t len, long *pv, long *pt,
                       long *pn)
{
    const char *p = tok;
    const char *end = tok + len;
    const char *s = p;

    *pt = -1;
    *pn = -1;
    while (p < end && *p != '/') {
        ++p;
    }
    if (!obj_parse_long(s, (size_t)(p - s), pv)) {
        return false;
    }
    if (p == end) {
        return true;
    }
    ++p;
    s = p;
    while (p < end && *p != '/') {
        ++p;
    }
    if (p > s && !obj_parse_long(s, (size_t)(p - s), pt)) {
        return false;
    }
    if (p == end) {
        return true;
    }
    ++p;
    s = p;
    while (p < end) {
        ++p;
    }
    return p == s || obj_parse_long(s, (size_t)(p - s), pn);
}

typedef struct ObjMat {
    char name[64];
    uint32_t id;
} ObjMat;

typedef struct ObjCtx {
    ObjVec pos;
    ObjVec nrm;
    ObjVec uv;
    ReCharacterVertex *verts;
    size_t vcount;
    size_t vcap;
    uint32_t *indices;
    size_t icount;
    size_t icap;
    ReSubmesh submeshes[RE_CHARACTER_MAX_SUBMESHES];
    uint32_t sub_count;
    ObjMat mats[RE_CHARACTER_MAX_MATERIALS];
    uint32_t mat_count;
    uint32_t current_material;
    bool current_ok;
} ObjCtx;

static ReImportStatus obj_add_vertex(ObjCtx *c, long vi, long ti, long ni,
                                      bool rotate, ReVec3 face_n)
{
    ReCharacterVertex v;
    ReVec3 p;
    ReVec3 n;
    float u = 0.0f;
    float w = 0.0f;

    if (vi < 0 || (size_t)vi >= c->pos.count) {
        return RE_IMPORT_ERR_INDEX_RANGE;
    }
    if (ni >= 0 && (size_t)ni >= c->nrm.count) {
        return RE_IMPORT_ERR_INDEX_RANGE;
    }
    if (ti >= 0 && (size_t)ti >= c->uv.count) {
        return RE_IMPORT_ERR_UV;
    }
    if (c->vcount >= RE_CHARACTER_MAX_VERTICES) {
        return RE_IMPORT_ERR_COUNT;
    }
    p = re_vec3_make(c->pos.data[(size_t)vi * 3u + 0u],
                     c->pos.data[(size_t)vi * 3u + 1u],
                     c->pos.data[(size_t)vi * 3u + 2u]);
    ri_rotate_vec(&p, rotate);
    if (!ri_coord_ok(p)) {
        return RE_IMPORT_ERR_COORD_RANGE;
    }
    if (ni >= 0) {
        n = re_vec3_make(c->nrm.data[(size_t)ni * 3u + 0u],
                         c->nrm.data[(size_t)ni * 3u + 1u],
                         c->nrm.data[(size_t)ni * 3u + 2u]);
        ri_rotate_vec(&n, rotate);
        n = re_vec3_normalize(n);
    } else {
        n = re_vec3_normalize(face_n);
        if (n.x == 0.0f && n.y == 0.0f && n.z == 0.0f) {
            n = re_vec3_make(0.0f, 1.0f, 0.0f);
        }
    }
    if (ti >= 0) {
        u = c->uv.data[(size_t)ti * 2u + 0u];
        w = c->uv.data[(size_t)ti * 2u + 1u];
        if (!isfinite(u) || !isfinite(w)) {
            return RE_IMPORT_ERR_UV;
        }
    }
    memset(&v, 0, sizeof v);
    v.position = p;
    v.normal = n;
    v.uv[0] = u;
    v.uv[1] = w;
    if (c->vcount == c->vcap) {
        size_t ncap = c->vcap == 0u ? 256u : c->vcap * 2u;
        ReCharacterVertex *nv = (ReCharacterVertex *)realloc(
            c->verts, ncap * sizeof *nv);

        if (nv == NULL) {
            return RE_IMPORT_ERR_OOM;
        }
        c->verts = nv;
        c->vcap = ncap;
    }
    c->verts[c->vcount++] = v;
    return RE_IMPORT_OK;
}

static ReImportStatus obj_add_index(ObjCtx *c, uint32_t idx)
{
    if (c->icount >= RE_CHARACTER_MAX_INDICES) {
        return RE_IMPORT_ERR_COUNT;
    }
    if (c->icount == c->icap) {
        size_t ncap = c->icap == 0u ? 768u : c->icap * 2u;
        uint32_t *ni = (uint32_t *)realloc(c->indices,
                                            ncap * sizeof *ni);

        if (ni == NULL) {
            return RE_IMPORT_ERR_OOM;
        }
        c->indices = ni;
        c->icap = ncap;
    }
    c->indices[c->icount++] = idx;
    return RE_IMPORT_OK;
}

static uint32_t obj_material(ObjCtx *c, const char *name, size_t len)
{
    uint32_t i;

    if (!c->current_ok) {
        if (c->mat_count == 0u) {
            (void)snprintf(c->mats[0].name, sizeof c->mats[0].name,
                           "default");
            c->mats[0].id = 0u;
            c->mat_count = 1u;
        }
        c->current_material = 0u;
        c->current_ok = true;
    }
    if (len == 0u || len >= sizeof c->mats[0].name) {
        return c->current_material;
    }
    for (i = 0u; i < c->mat_count; ++i) {
        if (strlen(c->mats[i].name) == len &&
            memcmp(c->mats[i].name, name, len) == 0) {
            return c->mats[i].id;
        }
    }
    if (c->mat_count >= RE_CHARACTER_MAX_MATERIALS) {
        c->current_material = UINT32_MAX;
        return UINT32_MAX;
    }
    memcpy(c->mats[c->mat_count].name, name, len);
    c->mats[c->mat_count].name[len] = '\0';
    c->mats[c->mat_count].id = c->mat_count;
    c->current_material = c->mat_count;
    ++c->mat_count;
    return c->current_material;
}

static ReImportStatus obj_line_face(ObjCtx *c, const char *p,
                                    const char *end, bool rotate,
                                    ReImportStatus *oom)
{
    long vi[512];
    long ti[512];
    long ni[512];
    size_t n = 0u;
    size_t first_vertex;
    ReVec3 pa;
    ReVec3 pb;
    ReVec3 pc;
    ReVec3 fn;
    size_t k;

    while (p < end) {
        const char *tok;
        size_t len;

        if (!obj_token(&p, end, &tok, &len)) {
            break;
        }
        if (n >= 512u) {
            return RE_IMPORT_ERR_COUNT;
        }
        if (!obj_corner(tok, len, &vi[n], &ti[n], &ni[n])) {
            return RE_IMPORT_ERR_INDEX_RANGE;
        }
        vi[n] = obj_index(vi[n], c->pos.count);
        ti[n] = obj_index(ti[n], c->uv.count);
        ni[n] = obj_index(ni[n], c->nrm.count);
        if (vi[n] < 0) {
            return RE_IMPORT_ERR_INDEX_RANGE;
        }
        ++n;
    }
    if (n < 3u) {
        return RE_IMPORT_ERR_NOT_TRIANGLES;
    }
    first_vertex = c->vcount;
    if (vi[0] < 0 || (size_t)vi[0] >= c->pos.count) {
        return RE_IMPORT_ERR_INDEX_RANGE;
    }
    pa = re_vec3_make(c->pos.data[(size_t)vi[0] * 3u + 0u],
                      c->pos.data[(size_t)vi[0] * 3u + 1u],
                      c->pos.data[(size_t)vi[0] * 3u + 2u]);
    pb = re_vec3_make(0.0f, 0.0f, 0.0f);
    pc = re_vec3_make(0.0f, 0.0f, 0.0f);
    if (vi[1] >= 0 && (size_t)vi[1] < c->pos.count) {
        pb = re_vec3_make(c->pos.data[(size_t)vi[1] * 3u + 0u],
                          c->pos.data[(size_t)vi[1] * 3u + 1u],
                          c->pos.data[(size_t)vi[1] * 3u + 2u]);
    }
    if (vi[2] >= 0 && (size_t)vi[2] < c->pos.count) {
        pc = re_vec3_make(c->pos.data[(size_t)vi[2] * 3u + 0u],
                          c->pos.data[(size_t)vi[2] * 3u + 1u],
                          c->pos.data[(size_t)vi[2] * 3u + 2u]);
    }
    fn = re_vec3_cross(re_vec3_sub(pb, pa), re_vec3_sub(pc, pa));
    for (k = 0u; k < n; ++k) {
        ReImportStatus st = obj_add_vertex(c, vi[k], ti[k], ni[k], rotate,
                                            fn);

        if (st != RE_IMPORT_OK) {
            *oom = st;
            return st;
        }
    }
    for (k = 1u; k + 1u < n; ++k) {
        ReImportStatus st;

        st = obj_add_index(c, (uint32_t)first_vertex);
        if (st != RE_IMPORT_OK) {
            return st;
        }
        st = obj_add_index(c, (uint32_t)(first_vertex + k));
        if (st != RE_IMPORT_OK) {
            return st;
        }
        st = obj_add_index(c, (uint32_t)(first_vertex + k + 1u));
        if (st != RE_IMPORT_OK) {
            return st;
        }
    }
    if (c->sub_count > 0u &&
        c->submeshes[c->sub_count - 1u].material == c->current_material) {
        c->submeshes[c->sub_count - 1u].index_count =
            (uint32_t)c->icount -
            c->submeshes[c->sub_count - 1u].first_index;
    } else {
        if (c->sub_count >= RE_CHARACTER_MAX_SUBMESHES) {
            return RE_IMPORT_ERR_COUNT;
        }
        c->submeshes[c->sub_count].first_index = (uint32_t)c->icount - 3u *
            (uint32_t)(n - 2u);
        c->submeshes[c->sub_count].index_count =
            3u * (uint32_t)(n - 2u);
        c->submeshes[c->sub_count].material = c->current_material;
        ++c->sub_count;
    }
    return RE_IMPORT_OK;
}

static ReImportStatus obj_parse(const void *obj, size_t n, ReImportedAsset *a)
{
    const char *p = (const char *)obj;
    const char *end = p + n;
    ObjCtx c;
    ReImportStatus st = RE_IMPORT_OK;

    memset(&c, 0, sizeof c);
    while (p < end && st == RE_IMPORT_OK) {
        const char *line = p;
        const char *le;
        const char *tok;
        size_t len;

        while (p < end && *p != '\n') {
            ++p;
        }
        le = p;
        if (p < end) {
            ++p;
        }
        if (!obj_token(&line, le, &tok, &len)) {
            continue;
        }
        if (len == 1u && tok[0] == 'v') {
            float x;
            float y;
            float z;
            const char *q = line;
            const char *t;

            if (!obj_token(&q, le, &t, &len) ||
                !obj_parse_float(t, len, &x) ||
                !obj_token(&q, le, &t, &len) ||
                !obj_parse_float(t, len, &y) ||
                !obj_token(&q, le, &t, &len) ||
                !obj_parse_float(t, len, &z) ||
                !obj_push3(&c.pos, x, y, z)) {
                st = RE_IMPORT_ERR_BOUNDS;
            }
        } else if (len == 2u && tok[0] == 'v' && tok[1] == 'n') {
            float x;
            float y;
            float z;
            const char *q = line;
            const char *t;

            if (!obj_token(&q, le, &t, &len) ||
                !obj_parse_float(t, len, &x) ||
                !obj_token(&q, le, &t, &len) ||
                !obj_parse_float(t, len, &y) ||
                !obj_token(&q, le, &t, &len) ||
                !obj_parse_float(t, len, &z) ||
                !obj_push3(&c.nrm, x, y, z)) {
                st = RE_IMPORT_ERR_BOUNDS;
            }
        } else if (len == 2u && tok[0] == 'v' && tok[1] == 't') {
            float x;
            float y;
            const char *q = line;
            const char *t;

            if (!obj_token(&q, le, &t, &len) ||
                !obj_parse_float(t, len, &x) ||
                !obj_token(&q, le, &t, &len) ||
                !obj_parse_float(t, len, &y) ||
                !obj_push2(&c.uv, x, y)) {
                st = RE_IMPORT_ERR_BOUNDS;
            }
        } else if (len == 1u && tok[0] == 'f') {
            st = obj_line_face(&c, line, le, true, &st);
        } else if (len == 6u && memcmp(tok, "usemtl", 6u) == 0) {
            const char *q = line;
            const char *t;

            if (!obj_token(&q, le, &t, &len)) {
                continue;
            }
            if (obj_material(&c, t, len) == UINT32_MAX) {
                st = RE_IMPORT_ERR_COUNT;
            }
        } else if (len == 1u && tok[0] == 'o') {
            /* object split: continue one character asset */
            continue;
        } else if (len == 1u && tok[0] == 'g') {
            continue;
        }
    }
    if (st != RE_IMPORT_OK) {
        free(c.pos.data);
        free(c.nrm.data);
        free(c.uv.data);
        free(c.verts);
        free(c.indices);
        return st;
    }
    if (c.icount == 0u || c.sub_count == 0u || c.pos.count == 0u) {
        free(c.pos.data);
        free(c.nrm.data);
        free(c.uv.data);
        free(c.verts);
        free(c.indices);
        return RE_IMPORT_ERR_COUNT;
    }
    if (!c.current_ok) {
        (void)obj_material(&c, "", 0u);
    }
    a->vertices = c.verts;
    a->indices = c.indices;
    a->mesh.vertices = c.verts;
    a->mesh.vertex_count = (uint32_t)c.vcount;
    a->mesh.indices = c.indices;
    a->mesh.index_count = (uint32_t)c.icount;
    a->submeshes = (ReSubmesh *)malloc(c.sub_count * sizeof *a->submeshes);
    if (a->submeshes == NULL) {
        free(c.pos.data);
        free(c.nrm.data);
        free(c.uv.data);
        free(c.verts);
        free(c.indices);
        a->vertices = NULL;
        a->indices = NULL;
        a->mesh.vertices = NULL;
        a->mesh.indices = NULL;
        return RE_IMPORT_ERR_OOM;
    }
    memcpy(a->submeshes, c.submeshes, c.sub_count * sizeof *a->submeshes);
    a->mesh.submeshes = a->submeshes;
    a->mesh.submesh_count = c.sub_count;
    a->material_count = c.mat_count == 0u ? 1u : c.mat_count;
    {
        uint32_t i;

        for (i = 0u; i < a->material_count; ++i) {
            material_default(&a->materials[i]);
        }
    }
    a->has_skeleton = false;
    a->clip_count = 0u;
    a->clips = NULL;
    a->state = RI_MAGIC_LIVE;
    free(c.pos.data);
    free(c.nrm.data);
    free(c.uv.data);
    return RE_IMPORT_OK;
}

/* Sidecar: "bone ..." then "joint ..." records. */
static ReImportStatus obj_apply_sidecar(const void *sc, size_t n,
                                        ReImportedAsset *a)
{
    const char *p = (const char *)sc;
    const char *end = p + n;
    uint32_t bone_count = 0u;
    int32_t parent_of[RE_ANIM_MAX_BONES];
    bool seen[RE_ANIM_MAX_BONES];
    uint32_t i;

    if (n == 0u) {
        return RE_IMPORT_OK;
    }
    memset(parent_of, 0, sizeof parent_of);
    memset(seen, 0, sizeof seen);
    while (p < end) {
        const char *line = p;
        const char *le;
        const char *tok;
        size_t len;

        while (p < end && *p != '\n') {
            ++p;
        }
        le = p;
        if (p < end) {
            ++p;
        }
        if (!obj_token(&line, le, &tok, &len) || tok[0] == '#') {
            continue;
        }
        if (len == 4u && memcmp(tok, "bone", 4u) == 0) {
            long par;
            float tx;
            float ty;
            float tz;
            float qx;
            float qy;
            float qz;
            float qw;
            const char *q = line;
            const char *t;
            float vals[7];
            size_t k;

            if (bone_count >= RE_ANIM_MAX_BONES) {
                return RE_IMPORT_ERR_COUNT;
            }
            if (!obj_token(&q, le, &t, &len) ||
                !obj_parse_long(t, len, &par)) {
                return RE_IMPORT_ERR_BOUNDS;
            }
            for (k = 0u; k < 7u; ++k) {
                if (!obj_token(&q, le, &t, &len) ||
                    !obj_parse_float(t, len, &vals[k])) {
                    return RE_IMPORT_ERR_BOUNDS;
                }
            }
            tx = vals[0]; ty = vals[1]; tz = vals[2];
            qx = vals[3]; qy = vals[4]; qz = vals[5]; qw = vals[6];
            if (par < -1 || par >= (long)bone_count) {
                return RE_IMPORT_ERR_HIERARCHY;
            }
            parent_of[bone_count] = (int32_t)par;
            seen[bone_count] = true;
            {
                ReAnimBone *b = &a->skeleton.bones[bone_count];

                b->parent = (int32_t)par;
                b->bind_translation = re_vec3_make(tx, ty, tz);
                b->bind_rotation = re_quat_normalize(
                    (ReQuat){qx, qy, qz, qw});
                b->limit_axis = re_vec3_make(0.0f, 1.0f, 0.0f);
                b->limit_lo = 0.0f;
                b->limit_hi = 0.0f;
                b->has_limit = false;
                if (!ri_vec_finite(b->bind_translation) ||
                    !ri_quat_finite(b->bind_rotation)) {
                    return RE_IMPORT_ERR_COORD;
                }
            }
            ++bone_count;
        } else if (len == 5u && memcmp(tok, "joint", 5u) == 0) {
            long vi;
            long vals[8];
            const char *q = line;
            const char *t;
            size_t k;
            uint32_t qsum = 0u;
            ReCharacterVertex *v;

            if (bone_count == 0u) {
                return RE_IMPORT_ERR_JOINT;
            }
            if (!obj_token(&q, le, &t, &len) ||
                !obj_parse_long(t, len, &vi) || vi < 0 ||
                (size_t)vi >= a->mesh.vertex_count) {
                return RE_IMPORT_ERR_JOINT;
            }
            for (k = 0u; k < 8u; ++k) {
                if (!obj_token(&q, le, &t, &len) ||
                    !obj_parse_long(t, len, &vals[k])) {
                    return RE_IMPORT_ERR_BOUNDS;
                }
            }
            v = &a->vertices[(size_t)vi];
            for (k = 0u; k < 4u; ++k) {
                long j = vals[k * 2u];
                long wq = vals[k * 2u + 1u];

                if (j < 0 || j >= (long)bone_count) {
                    return RE_IMPORT_ERR_JOINT;
                }
                if (wq < 0 || wq > 1048576) {
                    return RE_IMPORT_ERR_WEIGHT;
                }
                v->joint[k] = (uint16_t)j;
                v->weight[k] = (float)wq / 1048576.0f;
                qsum += (uint32_t)wq;
            }
            if (qsum != 0u && qsum != 1048576u) {
                return RE_IMPORT_ERR_WEIGHT;
            }
        }
    }
    if (bone_count == 0u) {
        return RE_IMPORT_OK;
    }
    a->skeleton.bone_count = bone_count;
    if (!re_anim_skeleton_validate(&a->skeleton)) {
        return RE_IMPORT_ERR_HIERARCHY;
    }
    /* Validate every vertex's joints for non-zero weights. */
    for (i = 0u; i < a->mesh.vertex_count; ++i) {
        const ReCharacterVertex *v = &a->vertices[i];
        uint32_t k;
        double sum = 0.0;

        for (k = 0u; k < 4u; ++k) {
            if (v->joint[k] >= bone_count && v->weight[k] != 0.0f) {
                return RE_IMPORT_ERR_JOINT;
            }
            sum += (double)v->weight[k];
        }
        if (sum != 0.0 && fabs(sum - 1.0) > 1.0 / 1048576.0) {
            return RE_IMPORT_ERR_WEIGHT;
        }
    }
    a->has_skeleton = true;
    return RE_IMPORT_OK;
}

ReImportStatus re_import_obj(const void *obj, size_t obj_n,
                             const void *sidecar, size_t sidecar_n,
                             ReImportedAsset *out)
{
    ReImportedAsset tmp;
    ReImportStatus st;

    if (obj == NULL || out == NULL || obj_n == 0u) {
        return RE_IMPORT_ERR_ARG;
    }
    if ((uint64_t)obj_n > RE_IMPORT_MAX_FILE_SIZE) {
        return RE_IMPORT_ERR_TOO_LARGE;
    }
    if (sidecar != NULL &&
        (uint64_t)sidecar_n > RE_IMPORT_MAX_FILE_SIZE) {
        return RE_IMPORT_ERR_TOO_LARGE;
    }
    if (out->state == RI_MAGIC_LIVE) {
        return RE_IMPORT_ERR_BUSY;
    }
    memset(&tmp, 0, sizeof tmp);
    st = obj_parse(obj, obj_n, &tmp);
    if (st == RE_IMPORT_OK && sidecar != NULL && sidecar_n > 0u) {
        st = obj_apply_sidecar(sidecar, sidecar_n, &tmp);
    }
    if (st != RE_IMPORT_OK) {
        /* obj_parse already released on its own errors; release the rest. */
        free(tmp.vertices);
        free(tmp.indices);
        free(tmp.submeshes);
        memset(&tmp, 0, sizeof tmp);
        return st;
    }
    *out = tmp;
    return RE_IMPORT_OK;
}

ReImportStatus re_import(const void *bytes, size_t n, ReImportedAsset *out)
{
    const uint8_t *b = (const uint8_t *)bytes;

    if (bytes == NULL || out == NULL || n == 0u) {
        return RE_IMPORT_ERR_ARG;
    }
    if ((uint64_t)n > RE_IMPORT_MAX_FILE_SIZE) {
        return RE_IMPORT_ERR_TOO_LARGE;
    }
    if (out->state == RI_MAGIC_LIVE) {
        return RE_IMPORT_ERR_BUSY;
    }
    if (n >= 12u && ri_rd_u32(b) == 0x46546C67u) {
        return import_gltf(b, n, out);
    }
    {
        size_t i = 0u;

        while (i < n && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' ||
                         b[i] == '\r')) {
            ++i;
        }
        if (i < n && b[i] == '{') {
            return import_gltf(b, n, out);
        }
    }
    return re_import_obj(bytes, n, NULL, 0u, out);
}

void re_import_destroy(ReImportedAsset *asset)
{
    uint32_t i;

    if (asset == NULL || asset->state != RI_MAGIC_LIVE) {
        return;
    }
    free(asset->vertices);
    free(asset->indices);
    free(asset->submeshes);
    if (asset->clips != NULL) {
        for (i = 0u; i < asset->clip_count; ++i) {
            uint32_t c;

            for (c = 0u; c < asset->clips[i].channel_count; ++c) {
                free((void *)asset->clips[i].channels[c].keys);
            }
        }
        free(asset->clips);
    }
    memset(asset, 0, sizeof *asset);
    asset->state = RI_MAGIC_DEAD;
}
