TEMPLATE = subdirs

SUBDIRS += \
    core \
    cli \
    cuda \
    GUI/acmb-gui.pro \
    tests \
    GuiTests/acmb-gui-tests.pro

core.file = acmb-lib.pro
cli.file = App/acmb-app.pro
cuda.file = Cuda/acmb-cuda.pro
tests.file = Tests/acmb-tests.pro
cli.depends = core
cuda.depends = core
tests.depends = core cuda
