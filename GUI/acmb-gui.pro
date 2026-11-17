TEMPLATE = app
TARGET = acmb-gui
CONFIG += console c++2a
CONFIG -= app_bundle
CONFIG -= qt

LIBS += -L/usr/local/lib/ -lraw
LIBS += -llensfun
LIBS += -lTinyTIFFShared_Release
LIBS += -ltbb
LIBS += -lcudart
LIBS += -lglfw
LIBS += -lvulkan
LIBS += -L/usr/local/lib/ -lCCfits
LIBS += -L/usr/local/lib/ -lcfitsio
LIBS += -lx265

LIBS += -L$$OUT_PWD/../ -lacmb-lib
LIBS += -L$$OUT_PWD/../Cuda/ -lacmb-cuda

INCLUDEPATH += $$PWD/../
DEPENDPATH += $$PWD/../

PRE_TARGETDEPS += $$OUT_PWD/../libacmb-lib.a
PRE_TARGETDEPS += $$OUT_PWD/../Cuda/libacmb-cuda.a

INCLUDEPATH += /usr/local/include
DEPENDPATH += /usr/local/include

INCLUDEPATH += "./imgui/"\
                "./imgui/backends/"
SOURCES += \
        ConverterWindow.cpp \
        ColorTemperatureWindow.cpp \
        CropWindow.cpp \
        DeconvWindow.cpp \
        SelectSkyGroundWindow.cpp \
        RegionalProcessing.cpp \
        RegionalStacker.cpp \
        FileDialog.cpp \
        FlatFieldWindow.cpp \
        FontRegistry.cpp \
        ImGuiFileDialog/ImGuiFileDialog.cpp \
        ImGuiHelpers.cpp \
        ImageReaderWindow.cpp \
        ImageWriterWindow.cpp \
        LevelsWindow.cpp \
        MainWindow.cpp \
        MenuItem.cpp \
        MenuItemsHolder.cpp \
        PipelineElementWindow.cpp \
        ResizeWindow.cpp \
        SaturationWindow.cpp \
        StackerWindow.cpp \
        DarkFrameWindow.cpp \
        Texture.cpp \
        imgui/backends/imgui_impl_glfw.cpp \
        imgui/backends/imgui_impl_vulkan.cpp \
        imgui/imgui.cpp \
        imgui/imgui_demo.cpp \
        imgui/imgui_draw.cpp \
        imgui/imgui_tables.cpp \
        imgui/imgui_widgets.cpp \
        main.cpp \
        window.cpp

HEADERS += \
    ConverterWindow.h \
    ColorTemperatureWindow.h \
    CropWindow.h \
    DeconvWindow.h \
    SelectSkyGroundWindow.h \
    SkyGroundSelection.h \
    SkyGroundMask.h \
    PipelineFrame.h \
    PreviewFrameCache.h \
    RegionalProcessing.h \
    RegionalStacker.h \
    RegionalSettingsUi.h \
    PipelineFrameGeometry.h \
    CropPreviewInteraction.h \
    FileDialog.h \
    FlatFieldWindow.h \
    FontRegistry.h \
    ImGuiFileDialog/ImGuiFileDialog.h \
    ImGuiFileDialog/ImGuiFileDialogConfig.h \
    ImGuiFileDialog/dirent/dirent.h \
    ImGuiFileDialog/stb/stb_image.h \
    ImGuiFileDialog/stb/stb_image_resize.h \
    ImGuiHelpers.h \
    ImageReaderWindow.h \
    ImageWriterWindow.h \
    LevelsWindow.h \
    MainWindow.h \
    MainWindowLayout.h \
    LayoutPreferences.h \
    AdaptivePanels.h \
    PipelineEditing.h \
    GuiInteractions.h \
    ScrollablePanels.h \
    TopToolbar.h \
    ToolLibrary.h \
    StepPresentation.h \
    MenuItem.h \
    MenuItemsHolder.h \
    PipelineElementWindow.h \
    ResizeWindow.h \
    SaturationWindow.h \
    Serializer.h \
    StackerWindow.h \
    DarkFrameWindow.h \
    DarkFrameAdjustment.h \
    Texture.h \
    imgui/backends/imgui_impl_glfw.h \
    imgui/backends/imgui_impl_vulkan.h \
    imgui/imconfig.h \
    imgui/imgui.h \
    imgui/imgui_internal.h \
    imgui/imstb_rectpack.h \
    imgui/imstb_textedit.h \
    imgui/imstb_truetype.h \
    tl/expected.hpp \
    window.h
