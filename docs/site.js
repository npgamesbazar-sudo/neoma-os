/* Noema OS site — capability demo, copy button, lazy emulator boot. */
(function () {
  "use strict";

  /* ---------- capability broker miniature ---------- */
  var log = document.getElementById("cap-log");
  var tick = 0;
  function stamp() {
    tick += 1;
    var s = String(tick);
    while (s.length < 3) s = "0" + s;
    return "[t+" + s + "]";
  }
  function line(html) {
    var p = document.createElement("p");
    p.innerHTML = '<span class="t">' + stamp() + "</span> " + html;
    log.appendChild(p);
    log.scrollTop = log.scrollHeight;
  }
  function granted(id) { return document.getElementById(id).checked; }

  var actions = {
    search: function () {
      line('ai-agent proposes plan: <span class="dim">search objects tag:security</span>');
      if (!granted("cap-read")) {
        line('<span class="deny">DENIED</span> READ not granted · audit #A' + tick);
        return;
      }
      if (!granted("cap-exec")) {
        line('<span class="deny">DENIED</span> EXEC not granted · audit #A' + tick);
        return;
      }
      line('<span class="ok">EXECUTED</span> read-only · 3 objects matched · cited by name');
    },
    note: function () {
      line('ai-agent proposes plan: <span class="dim">create object "shopping" tags:note</span>');
      if (!granted("cap-write")) {
        line('<span class="hold">HELD</span> WRITE not granted — waiting for your approval');
        line('<span class="dim">approve / cancel in the intent console · audit #A' + tick + "</span>");
        return;
      }
      line('<span class="ok">EXECUTED</span> object created · provenance: ai-agent · audited');
    },
    fetch: function () {
      line('ai-agent proposes plan: <span class="dim">https_get example.com/</span>');
      if (!granted("cap-net")) {
        line('<span class="deny">DENIED</span> NET not granted · no socket opened · audit #A' + tick);
        return;
      }
      line('<span class="ok">EXECUTED</span> TLS 1.3 · certificate chain verified · 200 OK');
    },
    delete: function () {
      line('ai-agent proposes plan: <span class="dim">delete object "shopping"</span>');
      line('<span class="hold">HELD</span> destructive step — approval required even with WRITE');
      line('<span class="dim">the model proposes; it never acts directly · audit #A' + tick + "</span>");
    }
  };

  document.querySelectorAll("[data-act]").forEach(function (btn) {
    btn.addEventListener("click", function () { actions[btn.dataset.act](); });
  });
  ["read", "exec", "write", "net", "cloud"].forEach(function (name) {
    document.getElementById("cap-" + name).addEventListener("change", function (e) {
      line(
        (e.target.checked ? '<span class="ok">GRANT</span> ' : '<span class="deny">REVOKE</span> ') +
        name.toUpperCase() + ' → ai-agent · audited'
      );
    });
  });

  /* ---------- copy button ---------- */
  document.querySelectorAll("[data-copy]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var text = document.getElementById("clone-cmds").innerText;
      function done() {
        btn.textContent = "Copied";
        setTimeout(function () { btn.textContent = "Copy"; }, 1600);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, done);
      } else { done(); }
    });
  });

  /* ---------- live demo: lazy-load v86, then the real boot path ---------- */
  var status = document.getElementById("status");
  var lamp = document.getElementById("lamp");
  var cover = document.getElementById("boot-cover");
  var btnBoot = document.getElementById("btn-boot");
  var btnRestart = document.getElementById("btn-restart");
  var btnFull = document.getElementById("btn-full");
  var emulator = null;

  function setStatus(t) { status.textContent = t; }

  function fetchBuffer(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error(url + " -> HTTP " + r.status);
      return r.arrayBuffer();
    });
  }

  function fetchDiskImage() {
    /* Disk image is stored base64-encoded (text-only push); decode + gunzip. */
    return fetch("noema.img.gz.b64").then(function (r) {
      if (!r.ok) throw new Error("noema.img.gz.b64 -> HTTP " + r.status);
      if (!("DecompressionStream" in window)) {
        throw new Error("This browser lacks DecompressionStream; please use a current Chrome, Edge, Firefox or Safari.");
      }
      return r.text();
    }).then(function (text) {
      var bin = atob(text.replace(/\s+/g, ""));
      var bytes = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      var stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      return new Response(stream).arrayBuffer();
    });
  }

  function loadEmulatorScript() {
    return new Promise(function (resolve, reject) {
      if (window.V86) { resolve(); return; }
      var s = document.createElement("script");
      s.src = "https://cdn.jsdelivr.net/npm/v86@0.5.553/build/libv86.js";
      s.onload = resolve;
      s.onerror = function () { reject(new Error("could not load the v86 emulator from CDN")); };
      document.head.appendChild(s);
    });
  }

  function boot() {
    btnBoot.disabled = true;
    setStatus("Downloading emulator and disk image (about 4.4 MB)…");
    Promise.all([
      loadEmulatorScript(),
      fetchBuffer("https://cdn.jsdelivr.net/gh/copy/v86@master/bios/seabios.bin"),
      fetchBuffer("https://cdn.jsdelivr.net/gh/copy/v86@master/bios/vgabios.bin"),
      fetchDiskImage()
    ]).then(function (results) {
      cover.style.display = "none";
      setStatus("Booting Noema…");
      emulator = new V86({
        wasm_path: "https://cdn.jsdelivr.net/npm/v86@0.5.553/build/v86.wasm",
        memory_size: 256 * 1024 * 1024,
        vga_memory_size: 32 * 1024 * 1024,
        screen_container: document.getElementById("screen_container"),
        bios: { buffer: results[1] },
        vga_bios: { buffer: results[2] },
        hda: { buffer: results[3] },
        autostart: true
      });
      var serial = "";
      emulator.add_listener("serial0-output-byte", function (b) {
        serial += String.fromCharCode(b);
        if (serial.indexOf("Noema is ready") !== -1) {
          setStatus("Running — click the screen to use mouse and keyboard.");
          lamp.classList.add("on");
          serial = "";
        }
      });
      emulator.add_listener("emulator-ready", function () {
        setStatus("Booting Noema… (a few seconds)");
        btnRestart.disabled = false;
        btnFull.disabled = false;
      });
    }).catch(function (e) {
      setStatus("Failed to start: " + e.message);
      btnBoot.disabled = false;
      btnBoot.textContent = "Try again";
    });
  }

  btnBoot.addEventListener("click", boot);
  btnRestart.addEventListener("click", function () {
    if (emulator) { setStatus("Restarting…"); emulator.restart(); }
  });
  btnFull.addEventListener("click", function () {
    var el = document.getElementById("wrap");
    if (el.requestFullscreen) el.requestFullscreen();
  });
})();

/* Premium motion layer: cursor parallax tilt + scroll reveal.
   Vanilla, transform-only, disabled for reduced motion / touch. */
(function () {
  "use strict";
  document.documentElement.classList.add("js");
  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var fine = window.matchMedia("(pointer: fine)").matches;
  if (!reduced && "IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
      });
    }, { threshold: 0.12 });
    document.querySelectorAll(".reveal").forEach(function (el) { io.observe(el); });
  } else {
    document.querySelectorAll(".reveal").forEach(function (el) { el.classList.add("in"); });
  }
  if (reduced || !fine) return;
  document.querySelectorAll("[data-tilt]").forEach(function (el) {
    var raf = null;
    el.addEventListener("pointermove", function (e) {
      if (raf) return;
      raf = requestAnimationFrame(function () {
        raf = null;
        var r = el.getBoundingClientRect();
        var x = (e.clientX - r.left) / r.width - 0.5;
        var y = (e.clientY - r.top) / r.height - 0.5;
        el.style.transform =
          "rotateY(" + (-9 + x * 13).toFixed(2) + "deg) rotateX(" +
          (4 - y * 9).toFixed(2) + "deg) translateZ(0)";
      });
    });
    el.addEventListener("pointerleave", function () {
      el.style.transition = "transform .6s cubic-bezier(.2,.7,.2,1)";
      el.style.transform = "rotateY(-9deg) rotateX(4deg)";
      setTimeout(function () { el.style.transition = ""; }, 650);
    });
  });
})();
