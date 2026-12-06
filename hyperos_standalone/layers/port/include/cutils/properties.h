// Copyright (C) 2026 SharkSpace-HyperOS-Port
// SPDX-License-Identifier: Apache-2.0
//
// NDK-compatible shim for AOSP <cutils/properties.h> so afme_framefx compiles
// against the public Android NDK (no private libcutils.so dependency, full
// app/system linker-namespace compatibility on HyperOS 1-4 / Android 14-17).

#pragma once

#include <string.h>
#include <sys/system_properties.h>

#ifndef PROPERTY_VALUE_MAX
#define PROPERTY_VALUE_MAX PROP_VALUE_MAX
#endif

static inline int property_get(const char* key, char* value, const char* default_value) {
    if (!key || !value) return 0;
    int len = __system_property_get(key, value);
    if (len > 0) return len;
    if (default_value) {
        size_t dlen = strlen(default_value);
        if (dlen >= PROPERTY_VALUE_MAX) dlen = PROPERTY_VALUE_MAX - 1;
        memcpy(value, default_value, dlen);
        value[dlen] = '\0';
        return (int)dlen;
    }
    value[0] = '\0';
    return 0;
}
