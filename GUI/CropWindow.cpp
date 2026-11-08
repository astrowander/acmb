#include "CropWindow.h"
#include "PipelineFrameGeometry.h"
#include "CropPreviewInteraction.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"

#include "./../Transforms/ResizeTransform.h"
#include "./../Transforms/DebayerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

namespace
{
    Rect ClampCropRect(Rect rect, const Size& imageSize)
    {
        if ( imageSize.width <= 0 || imageSize.height <= 0 )
            return rect;

        rect.width = std::clamp(rect.width, 1, imageSize.width);
        rect.height = std::clamp(rect.height, 1, imageSize.height);
        rect.x = std::clamp(rect.x, 0, imageSize.width - rect.width);
        rect.y = std::clamp(rect.y, 0, imageSize.height - rect.height);
        return rect;
    }
}

CropWindow::CropWindow(  )
: PipelineElementWindow( "Crop" )
, SettingsInterpolationUser<CropTransform>( this, { 0, 0, 10000, 10000 })
{
}

void CropWindow::DrawPipelineElementControls()
{
    Size inputBitmapSize = { 65535, 65535 };
    if ( auto pPrimaryInput = GetInput(); pPrimaryInput && pPrimaryInput->GetPreviewedFrameNumber() >=0 )
        if ( auto inputBitmapSizeExp = pPrimaryInput->GetBitmapSize() )
            inputBitmapSize = inputBitmapSizeExp.value();

    if ( inputBitmapSize.width <= 0 || inputBitmapSize.height <= 0 )
        return;

    _dstRect = ClampCropRect(_dstRect, inputBitmapSize);
    UI::DragInt( "Left", &_dstRect.x, 1.0f, 0, inputBitmapSize.width - _dstRect.width, "Left boundary of the crop area", nullptr );
    UI::DragInt( "Top", &_dstRect.y, 1.0f, 0, inputBitmapSize.height - _dstRect.height,"Top boundary of the crop area", nullptr);
    UI::DragInt( "Width", &_dstRect.width, 1.0f, 1, inputBitmapSize.width - _dstRect.x,  "Width of the crop area", nullptr);
    UI::DragInt( "Height", &_dstRect.height, 1.0f, 1, inputBitmapSize.height - _dstRect.y, "Height of the crop area", nullptr);
    _dstRect = ClampCropRect(_dstRect, inputBitmapSize);
}

void CropWindow::OnPreviewedFrameNumberChanged(int val)
{
    PipelineElementWindow::OnPreviewedFrameNumberChanged(val);
    _dstRect = GetInterpolatedSettings(GetPreviewedFrameNumber());

    OnInputChanged();
}

void CropWindow::OnKeyframeCommited()
{
    InsertOrAssignSettings(GetPreviewedFrameNumber(), _dstRect );
}

PipelineFrame CropWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex)
{
    if (source.bitmap->GetPixelFormat() == PixelFormat::Bayer16)
        source.bitmap = DebayerTransform::Debayer(source.bitmap, source.bitmap->GetCameraSettings());
    const auto rect = GetInterpolatedSettings(int(frameIndex));
    return TransformFrameGeometry(source, [&](IBitmapPtr bitmap) { return CropTransform::Crop(bitmap, rect); });
}

IBitmapPtr CropWindow::ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex)
{
    return ProcessFrameFromPrimaryInput({source, nullptr}, frameIndex).bitmap;
}

void CropWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _dstRect, out );
    SettingsInterpolationUser<CropTransform>::Serialize( out );
}

bool CropWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _dstRect = gui::Deserialize<Rect>( in, _remainingBytes );
    SettingsInterpolationUser<CropTransform>::Deserialize( in, _remainingBytes );
    return true;
}

int CropWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize() 
            + gui::GetSerializedStringSize( _dstRect ) 
            + SettingsInterpolationUser<CropTransform>::GetSerializedStringSize();
}

Expected<PipelineFrame, std::string> CropWindow::GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled)
{
    auto pInputBitmapOrErr = GetInputPreviewFrame(true, true, isCanceled);
    if ( !pInputBitmapOrErr )
        return unexpected(pInputBitmapOrErr.error());

    if ( forNextElement )
    {
        auto pInputBitmap = pInputBitmapOrErr->bitmap;

        const Size inputPreviewSize{ int(pInputBitmap->GetWidth()), int(pInputBitmap->GetHeight()) };
        const auto inputSizeExp = GetInput()->GetBitmapSize();
        if ( !inputSizeExp )
            return unexpected(inputSizeExp.error());

        const Size inputSize = inputSizeExp.value();
        const float xFactor = float(inputPreviewSize.width) / float(inputSize.width);
        const float yFactor = float(inputPreviewSize.height) / float(inputSize.height);

        const Rect cropArea
        {
            .x = std::clamp(int(_dstRect.x * xFactor), 0, inputPreviewSize.width - 1),
            .y = std::clamp(int(_dstRect.y * yFactor), 0, inputPreviewSize.height - 1),
            .width = std::clamp(int(_dstRect.width * xFactor), 1, inputPreviewSize.width - cropArea.x),
            .height = std::clamp(int(_dstRect.height * yFactor), 1, inputPreviewSize.height - cropArea.y)
        };

        const auto cropped = TransformFrameGeometry(*pInputBitmapOrErr,
            [&](IBitmapPtr bitmap) { return CropTransform::Crop(bitmap, cropArea); });
        if (fullSize) return cropped;
        const auto region = MainWindow::GetInstance().GetImageRegionAvail();
        const Size cropSize{cropArea.width, cropArea.height};
        const Size available{
            std::min(cropSize.width, std::max(1, int(region.width))),
            std::min(cropSize.height, std::max(1, int(region.height)))};
        auto finalSize = ResizeTransform::GetSizeWithPreservedRatio(cropSize, available);
        finalSize.width = std::max(1, finalSize.width);
        finalSize.height = std::max(1, finalSize.height);
        if (finalSize == cropSize) return cropped;
        return TransformFrameGeometry(cropped,
            [&](IBitmapPtr bitmap) { return ResizeTransform::Resize(bitmap, finalSize); });
    }

    return pInputBitmapOrErr->CloneImage();
}

Expected<Size, std::string> CropWindow::GetBitmapSize()
{
    return Size{ _dstRect.width, _dstRect.height };
}

void CropWindow::DrawOnPreviewImage(ImDrawList* pDrawList, ImVec2 topLeftPos, ImVec2 previewSize)
{
    auto input = GetInput();
    if (!input)
        return;
    auto origSize = input->GetBitmapSize();
    if ( !origSize )
        return;

    ImVec2 scale = 
    {
        previewSize.x / float( origSize->width ),
        previewSize.y / float( origSize->height )
    };

    RectF rectToDraw
    {
        .x = topLeftPos.x + _dstRect.x * scale.x,
        .y = topLeftPos.y + _dstRect.y * scale.y,
        .width = _dstRect.width * scale.x,
        .height = _dstRect.height * scale.y
    };

    pDrawList->AddRect( 
        ImVec2{ rectToDraw.x, rectToDraw.y },
        ImVec2{ rectToDraw.x + rectToDraw.width, rectToDraw.y + rectToDraw.height },
        IM_COL32( 255, 0, 0, 255 ),
        0.0f,
        ImDrawFlags_RoundCornersNone,
        3.0f
    );
}

bool CropWindow::DrawPreviewInteraction(ImVec2 topLeftPos, ImVec2 previewSize)
{
    const auto input = GetInput();
    if (!input)
        return false;
    const auto size = input->GetBitmapSize();
    if (!size || size->width <= 0 || size->height <= 0 || previewSize.x <= 0 || previewSize.y <= 0)
        return false;

    _dstRect = ClampCropRect(_dstRect, *size);
    return DrawCropBorderHandles(_dstRect, _dragStartRect, *size, topLeftPos, previewSize);
}

void CropWindow::OnInputChanged()
{
    auto pInput = GetInput();
    if ( !pInput )
        return;

    auto pBitmapSizeExp = pInput->GetBitmapSize();
    if ( !pBitmapSizeExp )
        return;

    const auto& bitmapSize = pBitmapSizeExp.value();

    _dstRect = ClampCropRect(_dstRect, bitmapSize);

    const std::pair<int, CropTransform::Settings> keyFrameAndSettings = GetKeyFrameForFrame(GetPreviewedFrameNumber());
    if ( keyFrameAndSettings.first == 0 )
    {
        const Rect clampedRect = ClampCropRect(keyFrameAndSettings.second, bitmapSize);

        InsertOrAssignSettings(0, clampedRect);
    }
}

REGISTER_TOOLS_ITEM( CropWindow );

ACMB_GUI_NAMESPACE_END

