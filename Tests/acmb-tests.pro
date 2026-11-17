TEMPLATE = app
CONFIG += console c++2a
CONFIG -= app_bundle
CONFIG -= qt

LIBS += -L$$OUT_PWD/../Cuda/ -lacmb-cuda
LIBS += -L$$OUT_PWD/../ -lacmb-lib
LIBS += -L/usr/local/lib/ -lraw
LIBS += -llensfun
LIBS += -lTinyTIFFShared_Release
LIBS += -ltbb
LIBS += -L/usr/local/lib/ -lCCfits
LIBS += -L/usr/local/lib/ -lcfitsio
LIBS += -lx265
LIBS += -lavformat -lavcodec -lavutil
LIBS += -lcudart

HEADERS += \
    TestRunner.h \
    test.h \
    testtools.h

SOURCES += \
    TestAffineTransform.cpp \
    TestBinningTransform.cpp \
    TestBitmap.cpp \
    TestBitmapDivisor.cpp \
    TestBitmapHealer.cpp \
    TestBitmapSubtractor.cpp \
    TestCenterObjectTransform.cpp \
    TestChannelEqualizer.cpp \
    TestColors.cpp \
    TestConverter.cpp \
    TestDeconvTransform.cpp \
    TestCropTransform.cpp \
    TestCudaStacker.cpp \
    TestDeaberrateTransform.cpp \
    TestDebayerTransform.cpp \
    TestDeflickerTransform.cpp \
    TestFastAligner.cpp \
    TestFitsDecoder.cpp \
    TestFitsEncoder.cpp \
    TestH265Encoder.cpp \
    TestHistogramBuilder.cpp \
    TestImageDecoder.cpp \
    TestImageEncoder.cpp \
    TestJpegDecoder.cpp \
    TestJpegEncoder.cpp \
    TestLevels.cpp \
    TestMedianBlurTransform.cpp \
    TestNewton2D.cpp \
    TestPipeline.cpp \
    TestPipelineFrame.cpp \
    TestRegionalProcessing.cpp \
    ../GUI/RegionalProcessing.cpp \
    ../GUI/RegionalStacker.cpp \
    TestPpmDecoder.cpp \
    TestPpmEncoder.cpp \
    TestRawDecoder.cpp \
    TestRegistrator.cpp \
    TestResizeTransform.cpp \
    TestRgbToHsl.cpp \
    TestRunner.cpp \
    TestSaturationTransform.cpp \
    TestColorTemperatureTransform.cpp \
    TestSerDecoder.cpp \
    TestSerEncoder.cpp \
    TestStacker.cpp \
    TestStarTrekTransform.cpp \
    TestTiffDecoder.cpp \
    TestTiffEncoder.cpp \
    TestWarpTransform.cpp \
    TestY4MDecoder.cpp \
    TestY4MEncoder.cpp \
    main.cpp \
    testtools.cpp

INCLUDEPATH += $$PWD/../
DEPENDPATH += $$PWD/../

PRE_TARGETDEPS += $$OUT_PWD/../libacmb-lib.a
PRE_TARGETDEPS += $$OUT_PWD/../Cuda/libacmb-cuda.a

INCLUDEPATH += /usr/local/include
DEPENDPATH += /usr/local/include
