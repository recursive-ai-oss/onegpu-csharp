using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;

[assembly: DisableRuntimeMarshalling]

namespace RecursiveAI.OneGpu.Vulkan.Interop;

/// <summary>The single native entry into the Vulkan loader; every other function is reached through it by pointer.</summary>
internal static unsafe partial class VulkanLoader
{
    const string LibraryAlias = "onegpu-vulkan-loader";
    const string Kernel32Alias = "onegpu-kernel32";
    internal const string EntryPoint = "vkGetInstanceProcAddr";

    static VulkanLoader()
    {
        NativeLibrary.SetDllImportResolver(typeof(VulkanLoader).Assembly, Resolve);
    }

    /// <summary>A library to try, and on Windows where the libraries it depends on may come from (null elsewhere).</summary>
    internal readonly record struct Candidate(string Library, DllImportSearchPath? Search);

    // ONEGPU_VULKAN_LIBRARY names a loader to use before the system's: a machine can have several (an old one in the system folder,
    // a newer one from an SDK), and the first found would otherwise win.
    //
    // Windows looks for a bare file name in the program's folder, the current directory and PATH, where anyone able to write a file
    // could put their own code. So only full paths are ever loaded there, and a bare name means a file in the system directory.
    // The full path is built here because .NET probes the program's folder for a bare name even when told to search System32 only.
    internal static List<Candidate> Candidates(string? custom, bool windows, bool macOS, string systemDirectory)
    {
        var list = new List<Candidate>(3);
        if (!windows)
        {
            if (!string.IsNullOrEmpty(custom))
            {
                list.Add(new(custom, null));
            }

            string[] system = macOS ? ["libvulkan.1.dylib", "libMoltenVK.dylib"] : ["libvulkan.so.1", "libvulkan.so"];
            foreach (var name in system)
            {
                list.Add(new(name, null));
            }

            return list;
        }

        const DllImportSearchPath fromSystem = DllImportSearchPath.System32;
        if (!string.IsNullOrEmpty(custom))
        {
            if (IsBareName(custom))
            {
                AddSystem(custom);
            }
            else if (IsFullWindowsPath(custom))
            {
                // Its dependencies come from its own folder and System32. Not from the program's folder: that is searched before
                // System32, so a copy of a system DLL lying there would be run.
                list.Add(new(custom.Replace('/', '\\'), DllImportSearchPath.UseDllDirectoryForDependencies | DllImportSearchPath.System32));
            }
        }

        AddSystem("vulkan-1.dll");
        return list;

        void AddSystem(string name)
        {
            // Without a system directory the joined path would be relative to the current drive.
            if (IsFullWindowsPath(systemDirectory))
            {
                list.Add(new(systemDirectory + "\\" + name, fromSystem));
            }
        }
    }

    // Spelled out instead of using System.IO.Path, whose answers follow the machine the code runs on.
    static bool IsBareName(string name) => name.AsSpan().IndexOfAny('\\', '/', ':') < 0;

    static bool IsFullWindowsPath(string path) =>
        path is ['\\' or '/', '\\' or '/', ..] || (path is [var drive, ':', '\\' or '/', ..] && char.IsAsciiLetter(drive));

    // The one way a loader is found, so that the availability check and the calls that follow it agree. The caller frees the handle.
    internal static bool TryLoadLoader(out nint handle)
    {
        var windows = OperatingSystem.IsWindows();
        return TryLoadFirst(Candidates(Environment.GetEnvironmentVariable("ONEGPU_VULKAN_LIBRARY"), windows,
            OperatingSystem.IsMacOS(), windows ? Environment.SystemDirectory : ""), out handle);
    }

    // A library that loads but lacks the loader's one entry point is passed over: calling into it would end the process.
    internal static bool TryLoadFirst(IEnumerable<Candidate> candidates, out nint handle)
    {
        foreach (var candidate in candidates)
        {
            if (candidate.Search is { } search)
            {
                // Not NativeLibrary: when a load with search flags fails, it tries again with a search that includes the
                // current directory and PATH. DllImportSearchPath has the values of LoadLibraryExW's flags.
                handle = LoadLibraryEx(candidate.Library, 0, (uint)search);
            }
            else if (!NativeLibrary.TryLoad(candidate.Library, out handle))
            {
                continue;
            }

            if (handle == 0)
            {
                continue;
            }

            if (NativeLibrary.TryGetExport(handle, EntryPoint, out _))
            {
                return true;
            }

            NativeLibrary.Free(handle);
        }

        handle = 0;
        return false;
    }

    /// <summary>
    /// An environment variable as native code, and so the loader, sees it. Outside Windows the runtime keeps its own copy of the
    /// environment, which misses what a program has set with the C library's <c>setenv</c>.
    /// </summary>
    internal static string? NativeVariable(string name)
    {
        if (OperatingSystem.IsWindows() || !NativeLibrary.TryGetExport(NativeLibrary.GetMainProgramHandle(), "getenv", out var getenv))
        {
            return Environment.GetEnvironmentVariable(name);
        }

        fixed (byte* n = System.Text.Encoding.UTF8.GetBytes(name + "\0"))
        {
            return Marshal.PtrToStringUTF8(((delegate* unmanaged<byte*, nint>)getenv)(n));
        }
    }

    static nint Resolve(string name, Assembly assembly, DllImportSearchPath? path)
    {
        // By full path, because .NET would take a kernel32.dll lying in the program's folder.
        if (name == Kernel32Alias)
        {
            return NativeLibrary.Load(Path.Combine(Environment.SystemDirectory, "kernel32.dll"));
        }

        if (name != LibraryAlias)
        {
            return 0;
        }

        if (TryLoadLoader(out var handle))
        {
            return handle;
        }

        // Returning 0 would make .NET search for a library named after the alias, in the folders Windows searches by default.
        return OperatingSystem.IsWindows() ? throw new DllNotFoundException("The Vulkan loader library was not found.") : 0;
    }

    [LibraryImport(Kernel32Alias, EntryPoint = "LoadLibraryExW", StringMarshalling = StringMarshalling.Utf16)]
    private static partial nint LoadLibraryEx(string library, nint reserved, uint flags);

    /// <summary>Finds an instance-level or global entry point (Vulkan 1.3 §4.1: vkGetInstanceProcAddr).</summary>
    [LibraryImport(LibraryAlias, EntryPoint = EntryPoint)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    public static partial nint GetInstanceProcAddr(nint instance, byte* name);
}
