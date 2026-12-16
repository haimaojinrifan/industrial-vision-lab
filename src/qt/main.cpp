#include "inspection_worker.h"
#include "mainwindow.h"

#include <QApplication>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("industrial_defect_detector"));

    qRegisterMetaType<InspectionOutput>("InspectionOutput");
    qRegisterMetaType<InspectionParams>("InspectionParams");

    MainWindow w;
    QString dumpUiPath;
    const QStringList args = app.arguments();
    for (int i = 1; i < args.size(); ++i) {
        if (args[i] == QStringLiteral("--dump-ui") && i + 1 < args.size()) {
            dumpUiPath = args[++i];
        } else {
            w.loadImage(args[i]);
        }
    }
    w.show();
    if (!dumpUiPath.isEmpty())
        w.enableAutoSnapshotAndQuit(dumpUiPath);

    return app.exec();
}
