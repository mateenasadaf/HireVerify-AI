
import inspect
import importlib
import chromadb

print("CHROMADB VERSION:", chromadb.__version__)

modules_to_check = [
    "chromadb.api.segment",
    "chromadb.api.rust",
    "chromadb.segment.impl.vector.local_persistent_hnsw",
]

for module_name in modules_to_check:
    print("\n" + "=" * 70)
    print("MODULE:", module_name)
    print("=" * 70)

    try:
        module = importlib.import_module(module_name)
        print("MODULE FILE:", getattr(module, "__file__", "Unknown"))

        for class_name in [
            "SegmentAPI",
            "PersistentLocalHnswSegment",
            "PersistentData",
        ]:
            cls = getattr(module, class_name, None)

            if cls is not None:
                print(f"\nCLASS: {class_name}")
                print("SOURCE:", inspect.getsourcefile(cls))

                if class_name == "PersistentLocalHnswSegment":
                    for method_name in [
                        "__init__",
                        "_get_metadata_file",
                        "_persist",
                    ]:
                        method = getattr(cls, method_name, None)
                        if method:
                            print(f"\n--- {method_name} ---")
                            try:
                                print(inspect.getsource(method))
                            except Exception as exc:
                                print("Could not read source:", exc)

                if class_name == "PersistentData":
                    print("METADATA FILE CONSTANT:",
                          getattr(cls, "METADATA_FILE", "Not defined"))

    except Exception as exc:
        print("IMPORT ERROR:", repr(exc))

print("\nINSPECTION COMPLETED")
