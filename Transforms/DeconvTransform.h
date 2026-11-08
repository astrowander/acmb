#pragma once

#include "basetransform.h"
#include <array>

ACMB_NAMESPACE_BEGIN

class DeconvTransform : public BaseTransform
{
public:
    // Per-field and process-wide retained PSF cache budgets. Solver buffers are separate.
    static constexpr size_t PSFMemoryLimitBytes = size_t(1024) * 1024 * 1024;

    struct Settings
    {
        // Detection threshold above the median, in [0, 100].
        double _thresholdPercents = 10;
        int _minStarSize = 5;
        int _maxStarSize = 25;
        int _iterations = 8;
        // Blend amount: 0 preserves the input, 1 applies the full restoration.
        double _intensity = 1.0;
        // Fixed background in native channel units (Gray uses element 0; RGB uses R/G/B).
        // Zero disables the background term; no automatic median estimation is performed.
        std::array<double, 3> _background = {};
        // Maximum covariance-component difference between models sharing a PSF (pixel^2).
        double _psfCovarianceStep = 0.25;
        // Desired circular star sigma, in original pixels. Limited locally so the
        // correction retains a representable, positive-definite covariance.
        double _targetSigma = 1.0;
    };

protected:
    Settings _settings;

    DeconvTransform(IBitmapPtr pSrcBitmap, const Settings& settings);

public:
    static std::shared_ptr<DeconvTransform> Create(IBitmapPtr pSrcBitmap, const Settings& settings);
    static std::shared_ptr<DeconvTransform> Create(PixelFormat, const Settings& settings);
    static IBitmapPtr ApplyTransform(IBitmapPtr pSrcBitmap, const Settings& settings);

    // Linearly interpolate all settings; integer values round to the nearest integer.
    // t must be in [0, 1].
    static Settings Interpolate(const Settings& a, const Settings& b, double t);
};

ACMB_NAMESPACE_END