/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 *
 * Zero-overhead no-op stub for afme_filter.h used when SHARK_DISABLE_LIVE_FILTERS=1
 * (Shark Nexus FG - HyperOS standalone build: pure Frame Generation + Upscaling + Lapis HUD-Clean).
 */
#include "afme_filter.h"

namespace afme {

bool FilterStack::hasScreenSpace() const { return false; }
bool FilterStack::needsMips() const { return false; }

void pollFilterProps() {}
bool filterEnabled() { return false; }
bool filterLive() { return false; }
FilterStack filterStack() { return FilterStack{}; }

bool FilterGL::complete() const { return false; }

bool Filter::init(const FilterGL&) {
    failed_ = true;
    return false;
}

void Filter::destroy() {
    gl_ = nullptr;
    progA_ = 0;
    progB_ = 0;
    failed_ = false;
}

void Filter::applyStageA(GLuint, GLuint, uint32_t, uint32_t, const FilterStack&) {}
void Filter::applyStageB(GLuint, GLuint, uint32_t, uint32_t, const FilterStack&, uint64_t) {}

}  // namespace afme
