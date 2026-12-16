// Multi-subject single-WebGL-context viewer for pycortex.
//
// Renders N cortical panels inside one shared <canvas> / THREE.WebGLRenderer
// via viewport + scissor passes, deduplicating mriview.Surface geometry and
// colormaps per unique subject, supporting pinned reference/template panels,
// proportional 3D/flatmap yoking, and FreeSurfer spherical registration
// (sphere.reg) cursor synchronization.

var multiview = (function (module) {
    var SURFACE_FOV = 45;

    function clamp(v, lo, hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    function isValidVoxel(v) {
        return !!(v && isFinite(v.x) && isFinite(v.y) && isFinite(v.z));
    }

    // Parse binary CXSM surfmap payload built by cortex/webgl/multiview.py.
    module.parseSurfmap = function (arrayBuffer) {
        if (!arrayBuffer || arrayBuffer.byteLength < 32) {
            throw new Error("Invalid surfmap buffer: too small");
        }
        var dv = new DataView(arrayBuffer);
        var magic = String.fromCharCode(
            dv.getUint8(0),
            dv.getUint8(1),
            dv.getUint8(2),
            dv.getUint8(3)
        );
        if (magic !== "CXSM") {
            throw new Error("Invalid surfmap magic: " + magic);
        }
        var version = dv.getUint32(4, true);
        if (version !== 1) {
            throw new Error("Unsupported surfmap version: " + version);
        }
        var hasHub = dv.getUint32(8, true) === 1;
        var nLeft = dv.getUint32(12, true);
        var nRight = dv.getUint32(16, true);
        var nHubLeft = dv.getUint32(20, true);
        var nHubRight = dv.getUint32(24, true);

        var offset = 32;
        function takeU32(count) {
            var arr = new Uint32Array(arrayBuffer, offset, count);
            offset += count * 4;
            return arr;
        }

        var out = {
            hasHub: hasHub,
            nLeft: nLeft,
            nRight: nRight,
            nHubLeft: nHubLeft,
            nHubRight: nHubRight,
            ctm2fs: {
                left: takeU32(nLeft),
                right: takeU32(nRight),
            },
            toHub: null,
            fromHub: null,
            fs2ctm: null,
        };
        if (hasHub) {
            out.toHub = {
                left: takeU32(nLeft),
                right: takeU32(nRight),
            };
            out.fromHub = {
                left: takeU32(nHubLeft),
                right: takeU32(nHubRight),
            };
        }
        return out;
    };

    function buildFS2CTMLookup(surfmap, hemi) {
        if (!surfmap.fs2ctm) {
            surfmap.fs2ctm = {};
        }
        if (surfmap.fs2ctm[hemi]) {
            return surfmap.fs2ctm[hemi];
        }
        var c2f = surfmap.ctm2fs[hemi];
        var maxIdx = 0;
        for (var i = 0; i < c2f.length; i++) {
            if (c2f[i] > maxIdx) maxIdx = c2f[i];
        }
        var inv = new Int32Array(maxIdx + 1);
        for (var j = 0; j < inv.length; j++) inv[j] = -1;
        for (var k = 0; k < c2f.length; k++) {
            inv[c2f[k]] = k;
        }
        surfmap.fs2ctm[hemi] = inv;
        return inv;
    }

    function cleanNumber(number, decimals) {
        if (isNaN(number)) return "NaN";
        decimals = decimals || 3;
        var cleaned = parseFloat(number).toPrecision(decimals);
        if (cleaned.indexOf("e") === -1 && cleaned.indexOf(".") !== -1) {
            cleaned = cleaned.replace(/0+$/, "");
        }
        if (cleaned[cleaned.length - 1] === ".") {
            cleaned = cleaned.substring(0, cleaned.length - 1);
        }
        if (cleaned.length > 8) {
            cleaned = parseFloat(cleaned).toExponential(2);
        }
        return cleaned;
    }

    function computeFoldedFraming(surf, aspect) {
        if (!surf || !surf.hemis || !surf.hemis.left || !surf.hemis.right) {
            return { target: [0, 0, 0], radius: 400 };
        }
        var lb = surf.hemis.left.boundingBox;
        var rb = surf.hemis.right.boundingBox;
        if (!lb || !rb) {
            return { target: [0, 0, 0], radius: 400 };
        }
        var minX = Math.min(lb.min.x, rb.min.x);
        var maxX = Math.max(lb.max.x, rb.max.x);
        var minY = Math.min(lb.min.y, rb.min.y);
        var maxY = Math.max(lb.max.y, rb.max.y);
        var minZ = Math.min(lb.min.z, rb.min.z);
        var maxZ = Math.max(lb.max.z, rb.max.z);
        var cx = (minX + maxX) / 2;
        var cy = (minY + maxY) / 2;
        var cz = (minZ + maxZ) / 2;

        var hx = (maxX - minX) / 2;
        var hy = (maxY - minY) / 2;
        var hz = (maxZ - minZ) / 2;
        var maxSpanH = Math.max(hx, hy);
        var asp = aspect > 0 && isFinite(aspect) ? aspect : 1.0;
        var tanHalf = Math.tan((SURFACE_FOV * Math.PI) / 360) * 0.8;
        var radius = Math.max(
            hz + hz / tanHalf,
            maxSpanH + maxSpanH / (tanHalf * Math.min(asp, 1.4))
        );
        return {
            target: [cx, cy, cz],
            radius: clamp(radius, 140, 560),
        };
    }

    function computeFlatFraming(surf, aspect) {
        if (!surf || typeof surf.flatViewBBox !== "function") {
            return null;
        }
        var box = surf.flatViewBBox();
        if (!box) return null;
        var asp = aspect > 0 && isFinite(aspect) ? aspect : 1.0;
        var halfH = (box.max[1] - box.min[1]) / 2;
        var halfW = (box.max[0] - box.min[0]) / 2;
        var radius =
            (Math.max(halfH, halfW / asp) /
                Math.tan((SURFACE_FOV * Math.PI) / 360)) *
            1.06;
        return {
            target: [
                (box.min[0] + box.max[0]) / 2,
                (box.min[1] + box.max[1]) / 2,
                0,
            ],
            radius: clamp(radius, 105, 595),
        };
    }

    function PanelView(controller, idx, cfg, containerEl) {
        this.controller = controller;
        this.index = idx;
        this.cfg = cfg;
        this.subject = cfg.subject;
        this.label = cfg.label || cfg.subject;
        this.isReference = !!cfg.is_reference;

        this.mix = 0.0;
        this._canonicalUnfold = 0.0;
        this.thickmix = 0.5;
        this.bumpyflat = viewopts.bumpy_flatmap == "true";
        this.dataAlpha = 1.0;
        this.leftvis = true;
        this.rightvis = true;
        this.marker = null;
        this._markerVer = 0;

        this.baseFolded = { target: [0, 0, 0], radius: 400 };
        this.baseFlat = null;
        this._framingReady = false;
        this._lastAspect = null;
        this._dragging = false;
        this._hoverRaf = null;
        this._pendingHover = null;

        this._buildDOM(containerEl);

        this.controls = new jsplot.LandscapeControls();
        this.controls.bind(this.interactEl);
        this.controls.allowTilt = viewopts.allow_tilt == "true";

        var self = this;
        this.controls.addEventListener("change", function () {
            self.schedule();
        });
        this.controls.addEventListener("pick", function (evt) {
            self.controller.handlePanelPick(self.index, evt.x, evt.y);
        });
        this.controls.addEventListener("dblpick", function () {
            self.controller.toggleMaximize(self.index);
        });

        this.dataviewsList = dataset.fromJSON(cfg.data);
        this.dataviews = {};
        for (var i = 0; i < this.dataviewsList.length; i++) {
            var dv = this.dataviewsList[i];
            dv._vertexAttribs = {};
            (function (viewObj) {
                viewObj.addEventListener("attribute", function (evt) {
                    viewObj._vertexAttribs[evt.name] = evt.value;
                    self.schedule();
                });
                viewObj.addEventListener("update", function () {
                    self.schedule();
                });
                viewObj.addEventListener("frameloaded", function () {
                    self.schedule();
                });
            })(dv);
            this.dataviews[dv.name] = dv;
        }
        this._populateDatasetSelect();

        this.active = null;
        this.loaded = $.Deferred();
        if (this.dataviewsList.length > 0) {
            this.setData(this.dataviewsList[0].name);
        } else {
            this.loaded.resolve();
        }
    }

    PanelView.prototype._buildDOM = function (containerEl) {
        var self = this;
        this.el = document.createElement("div");
        this.el.className = "mv-panel" + (this.isReference ? " mv-ref" : "");
        this.el.setAttribute("data-panel-index", String(this.index));

        this.interactEl = document.createElement("div");
        this.interactEl.className = "mv-interact";
        this.el.appendChild(this.interactEl);

        this.headerEl = document.createElement("div");
        this.headerEl.className = "mv-header";

        var leftGroup = document.createElement("div");
        leftGroup.className = "mv-header-left";
        if (this.isReference) {
            var badge = document.createElement("span");
            badge.className = "mv-badge-ref";
            badge.textContent = "Reference";
            leftGroup.appendChild(badge);
        }
        this.titleEl = document.createElement("span");
        this.titleEl.className = "mv-title";
        this.titleEl.textContent = this.label;
        leftGroup.appendChild(this.titleEl);

        this.subjPillEl = document.createElement("span");
        this.subjPillEl.className = "mv-subj-pill";
        this.subjPillEl.textContent = this.subject;
        leftGroup.appendChild(this.subjPillEl);

        this.dsetSelectEl = document.createElement("select");
        this.dsetSelectEl.className = "mv-dset-select";
        this.dsetSelectEl.style.display = "none";
        this.dsetSelectEl.addEventListener("change", function () {
            self.setData(self.dsetSelectEl.value);
        });
        leftGroup.appendChild(this.dsetSelectEl);

        var rightGroup = document.createElement("div");
        rightGroup.className = "mv-header-right";
        this.maxBtnEl = document.createElement("button");
        this.maxBtnEl.className = "mv-max-btn";
        this.maxBtnEl.title = "Maximize / restore panel";
        this.maxBtnEl.textContent = "\u2922";
        this.maxBtnEl.addEventListener("click", function (e) {
            e.stopPropagation();
            self.controller.toggleMaximize(self.index);
        });
        rightGroup.appendChild(this.maxBtnEl);

        this.headerEl.appendChild(leftGroup);
        this.headerEl.appendChild(rightGroup);
        this.el.appendChild(this.headerEl);

        this.loadMsgEl = document.createElement("div");
        this.loadMsgEl.className = "mv-load-msg";
        this.loadMsgEl.textContent = "Loading " + this.subject + "...";
        this.el.appendChild(this.loadMsgEl);

        this.readoutEl = document.createElement("div");
        this.readoutEl.className = "mv-readout";
        this.pickedEl = document.createElement("div");
        this.pickedEl.className = "mv-picked";
        this.hoverEl = document.createElement("div");
        this.hoverEl.className = "mv-hover";
        this.readoutEl.appendChild(this.pickedEl);
        this.readoutEl.appendChild(this.hoverEl);
        this.el.appendChild(this.readoutEl);

        this._buildColorbarDOM();

        this.interactEl.addEventListener("mousedown", function () {
            self._dragging = true;
            self.controller.setActivePanel(self.index);
        });
        window.addEventListener(
            "mouseup",
            function () {
                self._dragging = false;
            },
            true
        );
        window.addEventListener("blur", function () {
            self._dragging = false;
        });
        this.interactEl.addEventListener("mousemove", function (e) {
            if (self._dragging) return;
            var rect = self.interactEl.getBoundingClientRect();
            self._pendingHover = {
                x: e.clientX - rect.left,
                y: e.clientY - rect.top,
            };
            if (!self._hoverRaf) {
                self._hoverRaf = requestAnimationFrame(function () {
                    self._hoverRaf = null;
                    if (self._pendingHover && !self._dragging) {
                        var pt = self._pendingHover;
                        self._pendingHover = null;
                        self.controller.handlePanelHover(self.index, pt.x, pt.y);
                    }
                });
            }
        });
        this.interactEl.addEventListener("mouseleave", function () {
            self._pendingHover = null;
            self.hoverEl.style.display = "none";
        });

        containerEl.appendChild(this.el);
    };

    PanelView.prototype._buildColorbarDOM = function () {
        var self = this;
        this.colorbarEl = document.createElement("div");
        this.colorbarEl.className = "mv-colorbar";

        var row = document.createElement("div");
        row.className = "mv-colorbar-row";

        var ycol = document.createElement("div");
        ycol.className = "mv-colorbar-ycol";
        this.ymaxEl = document.createElement("span");
        this.ymaxEl.className = "mv-vlim";
        this.ymaxInputEl = document.createElement("input");
        this.ymaxInputEl.className = "mv-vlim-input";
        this.yminEl = document.createElement("span");
        this.yminEl.className = "mv-vlim";
        this.yminInputEl = document.createElement("input");
        this.yminInputEl.className = "mv-vlim-input";
        ycol.appendChild(this.ymaxEl);
        ycol.appendChild(this.ymaxInputEl);
        ycol.appendChild(this.yminEl);
        ycol.appendChild(this.yminInputEl);

        var main = document.createElement("div");
        main.className = "mv-colorbar-main";

        this.vminEl = document.createElement("span");
        this.vminEl.className = "mv-vlim";
        this.vminInputEl = document.createElement("input");
        this.vminInputEl.className = "mv-vlim-input";

        this.cbarImgEl = document.createElement("img");
        this.cbarImgEl.className = "mv-colorbar-img";
        this.cbarImgEl.title = "Click to change colormap";

        this.vmaxEl = document.createElement("span");
        this.vmaxEl.className = "mv-vlim";
        this.vmaxInputEl = document.createElement("input");
        this.vmaxInputEl.className = "mv-vlim-input";

        main.appendChild(this.vminEl);
        main.appendChild(this.vminInputEl);
        main.appendChild(this.cbarImgEl);
        main.appendChild(this.vmaxEl);
        main.appendChild(this.vmaxInputEl);

        row.appendChild(ycol);
        row.appendChild(main);

        this.cmapSelectEl = document.createElement("select");
        this.cmapSelectEl.className = "mv-cmap-select";

        this.colorbarEl.appendChild(row);
        this.colorbarEl.appendChild(this.cmapSelectEl);
        this.el.appendChild(this.colorbarEl);

        this.cbarImgEl.addEventListener("click", function (e) {
            e.stopPropagation();
            self._syncColorbarUI();
            var visible = self.cmapSelectEl.style.display === "block";
            self.cmapSelectEl.style.display = visible ? "none" : "block";
        });
        this.cmapSelectEl.addEventListener("change", function () {
            var cname = self.cmapSelectEl.value;
            if (self.active && window.colormaps[cname]) {
                self.active.cmapName = cname;
                self.active.setColormap(cname);
                self._syncColorbarUI();
                self.cmapSelectEl.style.display = "none";
                self.schedule();
            }
        });

        function bindLimitEdit(labelEl, inputEl, isMax, dim) {
            labelEl.addEventListener("click", function (e) {
                e.stopPropagation();
                if (!self.active) return;
                var cur = isMax
                    ? self.active.vmax[0].value[dim]
                    : self.active.vmin[0].value[dim];
                labelEl.style.display = "none";
                inputEl.value = cleanNumber(cur, 4);
                inputEl.style.display = "inline-block";
                inputEl.focus();
            });
            function commit() {
                inputEl.style.display = "none";
                labelEl.style.display = "inline-block";
                var parsed = parseFloat(inputEl.value);
                if (!isNaN(parsed) && self.active) {
                    if (isMax) self.active.setvmax(parsed, dim);
                    else self.active.setvmin(parsed, dim);
                    self._syncColorbarUI();
                    self.schedule();
                }
            }
            inputEl.addEventListener("blur", commit);
            inputEl.addEventListener("keyup", function (e) {
                if (e.keyCode === 13) commit();
            });
            labelEl.addEventListener(
                "wheel",
                function (e) {
                    e.preventDefault();
                    e.stopPropagation();
                    if (!self.active) return;
                    var cur = parseFloat(
                        isMax
                            ? self.active.vmax[0].value[dim]
                            : self.active.vmin[0].value[dim]
                    );
                    var step = e.shiftKey
                        ? Math.max(1e-4, Math.abs(cur) * 0.05)
                        : e.altKey
                          ? 0.025
                          : 0.25;
                    var nxt = e.deltaY <= 0 ? cur + step : cur - step;
                    if (isMax) self.active.setvmax(nxt, dim);
                    else self.active.setvmin(nxt, dim);
                    self._syncColorbarUI();
                    self.schedule();
                },
                { passive: false }
            );
        }
        bindLimitEdit(this.vminEl, this.vminInputEl, false, 0);
        bindLimitEdit(this.vmaxEl, this.vmaxInputEl, true, 0);
        bindLimitEdit(this.yminEl, this.yminInputEl, false, 1);
        bindLimitEdit(this.ymaxEl, this.ymaxInputEl, true, 1);
    };

    PanelView.prototype._populateDatasetSelect = function () {
        if (this.dataviewsList.length <= 1) {
            this.dsetSelectEl.style.display = "none";
            return;
        }
        this.dsetSelectEl.innerHTML = "";
        for (var i = 0; i < this.dataviewsList.length; i++) {
            var opt = document.createElement("option");
            opt.value = this.dataviewsList[i].name;
            opt.textContent = this.dataviewsList[i].name;
            this.dsetSelectEl.appendChild(opt);
        }
        this.dsetSelectEl.style.display = "inline-block";
    };

    PanelView.prototype._syncColorbarUI = function () {
        if (!this.active || !this.controller.showColorbars) {
            this.colorbarEl.style.display = "none";
            return;
        }
        var d0 = this.active.data[0];
        if (!d0 || d0.raw) {
            this.colorbarEl.style.display = "none";
            return;
        }
        this.colorbarEl.style.display = "flex";
        var is2d = this.active.data.length > 1;
        this.colorbarEl.className =
            "mv-colorbar" + (is2d ? " mv-colorbar-2d" : "");
        var cname = this.active.cmapName;
        var src = this.controller.cmapSrcs[cname];
        if (src) {
            this.cbarImgEl.src = src;
        }
        this.vminEl.textContent = cleanNumber(this.active.vmin[0].value[0], 3);
        this.vmaxEl.textContent = cleanNumber(this.active.vmax[0].value[0], 3);
        if (is2d) {
            this.yminEl.textContent = cleanNumber(this.active.vmin[0].value[1], 3);
            this.ymaxEl.textContent = cleanNumber(this.active.vmax[0].value[1], 3);
        }

        var opts = Object.keys(window.colormaps || {})
            .filter(function (k) {
                var im = window.colormaps[k] && window.colormaps[k].image;
                if (!im) return false;
                var h = im.naturalHeight || im.height;
                if (!h) return false;
                return is2d ? h > 1 : h === 1;
            })
            .sort();
        this.cmapSelectEl.innerHTML = "";
        for (var i = 0; i < opts.length; i++) {
            var opt = document.createElement("option");
            opt.value = opts[i];
            opt.textContent = opts[i];
            if (opts[i] === cname) opt.selected = true;
            this.cmapSelectEl.appendChild(opt);
        }
    };

    PanelView.prototype.setData = function (name) {
        var dv = this.dataviews[name];
        if (!dv) return;
        var prevSubject = this.subject;
        this.active = dv;
        this.subject = dv.data[0].subject;
        if (this.subjPillEl) this.subjPillEl.textContent = this.subject;
        if (this.hoverEl) this.hoverEl.style.display = "none";
        if (prevSubject && prevSubject !== this.subject) {
            this._framingReady = false;
            this._lastAspect = null;
            this.clearMarker();
        }
        if (this.dsetSelectEl) this.dsetSelectEl.value = name;
        this._syncColorbarUI();
        if (this.controller && this.controller._initMovieUI) {
            this.controller._initMovieUI();
        }

        var self = this;
        var surf = this.controller.surfaces[this.subject];
        var surfLoaded = surf ? surf.loaded : $.Deferred().resolve();
        $.when(surfLoaded, dv.loaded).done(function () {
            dv.set();
            self.loadMsgEl.style.display = "none";
            if (self.marker) {
                self.marker.voxel = self.controller._voxelForCTMVertex(
                    self,
                    self.marker.hemi,
                    self.marker.ctmIdx
                );
                self._updatePickedReadout();
            }
            self.loaded.resolve();
            self.schedule();
        });
    };

    PanelView.prototype.ensureBaseFraming = function (aspect) {
        var surf = this.controller.surfaces[this.subject];
        if (!surf || surf.loaded.state() !== "resolved") return;
        var asp = aspect > 0 && isFinite(aspect) ? aspect : 1.0;
        if (
            this._framingReady &&
            this._lastAspect !== null &&
            Math.abs(this._lastAspect - asp) < 0.02
        ) {
            return;
        }
        this._lastAspect = asp;
        this.baseFolded = computeFoldedFraming(surf, asp);
        this.baseFlat = computeFlatFraming(surf, asp);
        if (!this._framingReady) {
            this._framingReady = true;
            this.controls.setFoldedTarget(this.baseFolded.target.slice());
            if (this.baseFlat) {
                this.controls.setFlatTarget(this.baseFlat.target.slice());
            }
            this.controls.setRadius(this.baseFolded.radius);
        } else if (this.baseFlat) {
            this.controls.setFlatTarget(this.baseFlat.target.slice());
        }
    };

    PanelView.prototype.hasFlatmap = function () {
        var surf = this.controller.surfaces[this.subject];
        return !!(
            surf &&
            surf.flatlims !== undefined &&
            surf.names &&
            surf.names.length > 1
        );
    };

    PanelView.prototype.getInflateMix = function () {
        var surf = this.controller.surfaces[this.subject];
        if (!surf || !surf.names || surf.names.length <= 1) return 0;
        var idx = surf.names.indexOf("inflated");
        if (idx < 0) {
            idx = surf.names.length > 2 ? 1 : 0;
        }
        return clamp(idx / (surf.names.length - 1), 0, 1);
    };

    PanelView.prototype._mixToCanonical = function (mix) {
        mix = clamp(mix, 0, 1);
        var infMix = this.getInflateMix();
        if (this.hasFlatmap()) {
            if (mix <= infMix) {
                return infMix > 0 ? mix / infMix : 0;
            }
            var span = 1 - infMix;
            return span > 0 ? 1 + (mix - infMix) / span : 1;
        }
        return infMix > 0 ? clamp(mix / infMix, 0, 1) : 0;
    };

    PanelView.prototype._canonicalToMix = function (u) {
        u = clamp(u, 0, 2);
        var infMix = this.getInflateMix();
        if (this.hasFlatmap()) {
            if (u <= 1) {
                return u * infMix;
            }
            return infMix + (u - 1) * (1 - infMix);
        }
        return u <= 1 ? u * infMix : infMix;
    };

    PanelView.prototype.getCanonicalUnfold = function () {
        return this._canonicalUnfold;
    };

    PanelView.prototype.getBaseFramingForMix = function (mix) {
        var surf = this.controller.surfaces[this.subject];
        var flatFactor = 0;
        if (surf && surf.flatlims !== undefined && this.baseFlat) {
            var smix = mix * (surf.names.length - 1);
            var factor = 1 - Math.abs(smix - (surf.names.length - 1));
            flatFactor = clamp(factor, 0, 1);
        }
        if (this.baseFlat && flatFactor > 0) {
            return {
                target: flatFactor > 0.5 ? this.baseFlat.target : this.baseFolded.target,
                radius:
                    (1 - flatFactor) * this.baseFolded.radius +
                    flatFactor * this.baseFlat.radius,
            };
        }
        return {
            target: this.baseFolded.target,
            radius: this.baseFolded.radius,
        };
    };

    PanelView.prototype._applyMix = function (mix, canonicalU) {
        var oldBase = this.getBaseFramingForMix(this.mix);
        this.mix = clamp(mix, 0, 1);
        this._canonicalUnfold = clamp(canonicalU, 0, 2);
        var surf = this.controller.surfaces[this.subject];
        var clipped = 0;
        if (surf && surf.flatlims !== undefined && surf.names) {
            var smix = this.mix * (surf.names.length - 1);
            clipped = clamp(1 - Math.abs(smix - (surf.names.length - 1)), 0, 1);
        }
        this._lastClippedSet = clipped;
        this.controls.setMix(clipped);
        if ((this.mix === 0 || this.mix === 1) && this.controls._momentum) {
            this.controls._momentum.change = [0, 0];
        }
        var newBase = this.getBaseFramingForMix(this.mix);
        if (
            this._framingReady &&
            oldBase.radius > 0 &&
            newBase.radius > 0 &&
            Math.abs(newBase.radius - oldBase.radius) > 1e-4
        ) {
            this.controls.setRadius(
                this.controls.radius * (newBase.radius / oldBase.radius)
            );
        }
        if (
            this.controller.yokeController &&
            this.controller.yokeController.enabled &&
            !this.controller.yokeController._propagating
        ) {
            this.controller.yokeController._broadcast(this.index);
        }
        this.schedule();
    };

    PanelView.prototype.setMix = function (mix) {
        mix = clamp(mix, 0, 1);
        this._applyMix(mix, this._mixToCanonical(mix));
    };

    PanelView.prototype.setCanonicalUnfold = function (u) {
        u = clamp(u, 0, 2);
        this._applyMix(this._canonicalToMix(u), u);
    };

    PanelView.prototype.resetCamera = function (azimuth, altitude, mix) {
        if (mix !== undefined) {
            this.setMix(mix);
        }
        var surf = this.controller.surfaces[this.subject];
        var rect = this.el.getBoundingClientRect();
        var asp = rect.height > 0 ? rect.width / rect.height : 1.0;
        if (surf && surf.loaded.state() === "resolved") {
            this.baseFolded = computeFoldedFraming(surf, asp);
            this.baseFlat = computeFlatFraming(surf, asp);
        }
        this.controls.setFoldedTarget(this.baseFolded.target.slice());
        if (this.baseFlat) {
            this.controls.setFlatTarget(this.baseFlat.target.slice());
        }
        if (this.controls._momentum) {
            this.controls._momentum.change = [0, 0];
        }
        var base = this.getBaseFramingForMix(this.mix);
        if (azimuth !== undefined) this.controls.setAzimuth(azimuth);
        if (altitude !== undefined) this.controls.setAltitude(altitude);
        this.controls.setTarget(base.target.slice());
        this.controls.setRadius(base.radius);
        this.schedule();
    };

    PanelView.prototype.setMarker = function (hemi, ctmIdx, voxel, isSource) {
        var surf = this.controller.surfaces[this.subject];
        if (!surf || !surf.hemis || !surf.hemis[hemi]) return;
        var ptidx = surf.hemis[hemi].indexMap[ctmIdx];
        if (ptidx === undefined) return;
        this.marker = {
            hemi: hemi,
            ctmIdx: ctmIdx,
            ptidx: ptidx,
            voxel: isValidVoxel(voxel) ? voxel : null,
            isSource: !!isSource,
        };
        this._markerVer += 1;
        this._updatePickedReadout();
    };

    PanelView.prototype.clearMarker = function () {
        this.marker = null;
        this._markerVer += 1;
        this.pickedEl.style.display = "none";
    };

    PanelView.prototype._formatReadout = function (hemi, ctmIdx, ptidx, voxel) {
        var surfmap = this.controller.surfmaps[this.subject];
        var fsVert = ctmIdx;
        if (surfmap && surfmap.ctm2fs && surfmap.ctm2fs[hemi]) {
            if (ctmIdx < surfmap.ctm2fs[hemi].length) {
                fsVert = surfmap.ctm2fs[hemi][ctmIdx];
            }
        }
        var hemiShort = hemi === "left" ? "lh" : "rh";
        var locStr = hemiShort + " #" + fsVert;

        var valStr = this.readValueStringAt(hemi, ctmIdx, ptidx, voxel);
        if (valStr !== null) {
            return valStr + " (" + locStr + ")";
        }
        return locStr;
    };

    PanelView.prototype.readValueStringAt = function (hemi, ctmIdx, ptidx, voxel) {
        var dv = this.active;
        if (!dv || !dv.data || dv.data.length === 0 || dv.data[0].raw) {
            return null;
        }
        var fframe =
            dv.frames > 1
                ? Math.floor(((dv.frame + dv.delay) * (dv.rate || 1)).mod(dv.frames))
                : 0;
        var vals = null;
        if (dv.vertex) {
            var hemiIdx = hemi === "left" ? 0 : 1;
            vals = [];
            for (var i = 0; i < dv.data.length; i++) {
                var d = dv.data[i];
                if (!d.verts || !d.verts[fframe]) {
                    return null;
                }
                if (
                    d.nanmasks &&
                    d.nanmasks[fframe] &&
                    d.nanmasks[fframe][hemiIdx].array[ptidx] < 0.5
                ) {
                    vals.push(NaN);
                } else {
                    vals.push(d.verts[fframe][hemiIdx].array[ptidx]);
                }
            }
        } else if (isValidVoxel(voxel)) {
            if (
                dv.data.length > 1 &&
                typeof mriview !== "undefined" &&
                mriview.volumeGeomsMatch &&
                !mriview.volumeGeomsMatch(dv)
            ) {
                return null;
            }
            var d0 = dv.data[0];
            if (!d0.textures || !d0.textures[fframe]) return null;
            var nx = d0.shape[0];
            var ny = d0.shape[1];
            var nz = d0.numslices;
            var nu = d0.mosaic[0];
            var x = Math.round(voxel.x);
            var y = Math.round(voxel.y);
            var z = Math.round(voxel.z);
            if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || (nz && z >= nz)) {
                return null;
            }
            var u = z % nu;
            var v = Math.floor(z / nu);
            var j0 = 1 + u * (nx + 1) + x;
            var k0 = 1 + v * (ny + 1) + y;
            var nj = d0.textures[fframe].image.width;
            var lin = k0 * nj + j0;
            vals = [];
            for (var k = 0; k < dv.data.length; k++) {
                var dk = dv.data[k];
                if (!dk.textures || !dk.textures[fframe]) return null;
                var arr = dk.textures[fframe].image.data;
                if (lin < 0 || lin >= arr.length) return null;
                vals.push(arr[lin]);
            }
        }
        if (!vals) return null;
        var allNaN = true;
        for (var j = 0; j < vals.length; j++) {
            if (!isNaN(vals[j])) {
                allNaN = false;
                break;
            }
        }
        if (allNaN) return null;
        var formatted = vals
            .map(function (val) {
                return cleanNumber(val, 3);
            })
            .join(", ");
        return vals.length > 1 ? "(" + formatted + ")" : formatted;
    };

    PanelView.prototype._updatePickedReadout = function () {
        if (!this.marker) {
            this.pickedEl.style.display = "none";
            return;
        }
        this.pickedEl.textContent = this._formatReadout(
            this.marker.hemi,
            this.marker.ctmIdx,
            this.marker.ptidx,
            this.marker.voxel
        );
        this.pickedEl.className =
            "mv-picked" + (this.marker.isSource ? " mv-picked-source" : "");
        this.pickedEl.style.display = "block";
    };

    PanelView.prototype.schedule = function () {
        this.controller.schedule();
    };

    module.PanelView = PanelView;

    // Synchronizes camera orientation, normalized zoom/pan, and surface unfolding.
    module.YokeController = function (viewers) {
        this.viewers = viewers;
        this.enabled = false;
        this._propagating = false;
        this._listeners = [];

        var self = this;
        viewers.forEach(function (v, idx) {
            var listener = function () {
                if (!self.enabled || self._propagating) return;
                self._broadcast(idx);
            };
            v.controls.addEventListener("change", listener);
            self._listeners.push([v, listener]);
        });
    };

    module.YokeController.prototype.setEnabled = function (on) {
        this.enabled = !!on;
    };

    module.YokeController.prototype._broadcast = function (sourceIdx) {
        var src = this.viewers[sourceIdx];
        if (!src) return;
        var directControlsMix =
            src._lastClippedSet !== undefined &&
            Math.abs(src.controls.mix - src._lastClippedSet) > 1e-6;
        if (directControlsMix && (!src.hasFlatmap || src.hasFlatmap())) {
            var dMix = clamp(src.controls.mix, 0, 1);
            src._canonicalUnfold = 1.0 + dMix;
            src.mix = src._canonicalToMix ? src._canonicalToMix(src._canonicalUnfold) : dMix;
            src._lastClippedSet = dMix;
        }
        var srcU = src.getCanonicalUnfold ? src.getCanonicalUnfold() : 2.0 * src.mix;
        var srcHasFlat = src.hasFlatmap ? src.hasFlatmap() : false;

        var srcCurBase = src.getBaseFramingForMix
            ? src.getBaseFramingForMix(src.mix)
            : { target: [0, 0, 0], radius: 400 };
        var srcCurBaseRad = Math.max(1, srcCurBase.radius || 400);
        var zoomRatio = src.controls.radius / srcCurBaseRad;

        var srcFoldedBase = src.getBaseFramingForMix
            ? src.getBaseFramingForMix(0)
            : srcCurBase;
        var srcFoldedRad = Math.max(1, srcFoldedBase.radius || 400);
        var srcFoldedTarget = src.controls._foldedtarget
            ? src.controls._foldedtarget.toArray()
            : src.controls.target.toArray();
        var srcFoldedAz =
            src.controls._foldedazimuth !== undefined
                ? src.controls._foldedazimuth
                : src.controls.azimuth;
        var srcFoldedAlt =
            src.controls._foldedaltitude !== undefined
                ? src.controls._foldedaltitude
                : src.controls.altitude;

        var srcFlatBase = src.getBaseFramingForMix
            ? src.getBaseFramingForMix(1)
            : srcCurBase;
        var srcFlatRad = Math.max(1, srcFlatBase.radius || 400);
        var srcFlatTarget = src.controls._flattarget
            ? src.controls._flattarget.toArray()
            : src.controls.target.toArray();
        var srcFlatAz =
            src.controls._flatazimuth !== undefined
                ? src.controls._flatazimuth
                : 180;
        var srcFlatAlt =
            src.controls._flataltitude !== undefined
                ? src.controls._flataltitude
                : 0.1;

        function mapTarget(tgt, sBase, dBase, sRad, dRad) {
            var same =
                Math.abs(dRad - sRad) < 1e-4 &&
                Math.abs(dBase.target[0] - sBase.target[0]) < 1e-4 &&
                Math.abs(dBase.target[1] - sBase.target[1]) < 1e-4 &&
                Math.abs(dBase.target[2] - sBase.target[2]) < 1e-4;
            if (same) return tgt.slice();
            var sc = dRad / sRad;
            return [
                (tgt[0] - sBase.target[0]) * sc + dBase.target[0],
                (tgt[1] - sBase.target[1]) * sc + dBase.target[1],
                (tgt[2] - sBase.target[2]) * sc + dBase.target[2],
            ];
        }

        this._propagating = true;
        try {
            for (var i = 0; i < this.viewers.length; i++) {
                if (i === sourceIdx) continue;
                var dst = this.viewers[i];
                var dstHasFlat = dst.hasFlatmap ? dst.hasFlatmap() : false;
                if (directControlsMix && dstHasFlat) {
                    var targetCtrlMix = clamp(src.controls.mix, 0, 1);
                    dst._canonicalUnfold = 1.0 + targetCtrlMix;
                    dst.mix = dst._canonicalToMix
                        ? dst._canonicalToMix(dst._canonicalUnfold)
                        : targetCtrlMix;
                    dst._lastClippedSet = targetCtrlMix;
                    dst.controls.setMix(targetCtrlMix);
                } else if (typeof dst.setCanonicalUnfold === "function") {
                    dst.setCanonicalUnfold(srcU);
                } else if (typeof dst.setMix === "function") {
                    dst.setMix(src.mix);
                } else if (typeof dst.controls.setMix === "function") {
                    dst.controls.setMix(src.mix);
                }
                dst.thickmix = src.thickmix;
                dst.bumpyflat = src.bumpyflat;
                dst.leftvis = src.leftvis;
                dst.rightvis = src.rightvis;

                var dstFoldedBase = dst.getBaseFramingForMix
                    ? dst.getBaseFramingForMix(0)
                    : { target: [0, 0, 0], radius: 400 };
                var dstFoldedRad = Math.max(1, dstFoldedBase.radius || 400);
                dst.controls._foldedazimuth = srcFoldedAz;
                dst.controls._foldedaltitude = srcFoldedAlt;
                dst.controls.setFoldedTarget(
                    mapTarget(
                        srcFoldedTarget,
                        srcFoldedBase,
                        dstFoldedBase,
                        srcFoldedRad,
                        dstFoldedRad
                    )
                );

                if (srcHasFlat && dstHasFlat) {
                    var dstFlatBase = dst.getBaseFramingForMix
                        ? dst.getBaseFramingForMix(1)
                        : dstFoldedBase;
                    var dstFlatRad = Math.max(1, dstFlatBase.radius || 400);
                    dst.controls._flatazimuth = srcFlatAz;
                    dst.controls._flataltitude = srcFlatAlt;
                    dst.controls.setFlatTarget(
                        mapTarget(
                            srcFlatTarget,
                            srcFlatBase,
                            dstFlatBase,
                            srcFlatRad,
                            dstFlatRad
                        )
                    );
                }

                // Re-blend live azimuth/altitude/target cleanly without overwriting _folded*.
                dst.controls.setMix(dst.controls.mix);

                var dstCurBase = dst.getBaseFramingForMix
                    ? dst.getBaseFramingForMix(dst.mix)
                    : dstFoldedBase;
                var dstCurBaseRad = Math.max(1, dstCurBase.radius || 400);
                var sameCurFraming = Math.abs(dstCurBaseRad - srcCurBaseRad) < 1e-4;
                if (sameCurFraming && dst.controls.mix === src.controls.mix) {
                    dst.controls.setRadius(src.controls.radius);
                } else {
                    dst.controls.setRadius(zoomRatio * dstCurBaseRad);
                }
                dst.schedule();
            }
        } finally {
            this._propagating = false;
        }
    };

    module.YokeController.prototype.destroy = function () {
        this._listeners.forEach(function (pair) {
            pair[0].controls.removeEventListener("change", pair[1]);
        });
        this._listeners = [];
    };

    function MultiViewer(opts) {
        this.opts = opts;
        this.yokeEnabled = !!opts.yoke;
        this.syncCursor = !!opts.sync_cursor;
        this.showColorbars = true;
        this.overlaysVisible = {};
        var ovList = (viewopts && viewopts.overlays_visible) || ["rois", "sulci"];
        for (var oi = 0; oi < ovList.length; oi++) {
            this.overlaysVisible[ovList[oi]] = true;
        }
        this.labelLayers = {};
        var lblList = (viewopts && viewopts.labels_visible) || ["rois"];
        for (var lbli = 0; lbli < lblList.length; lbli++) {
            this.labelLayers[lblList[lbli]] = true;
        }
        this.labelsVisible = lblList.length > 0;

        this.activePanelIdx = 0;
        this.maximizedIdx = null;
        this._scheduled = false;
        this._playing = false;
        this._playStart = 0;
        this._playFrame = 0;

        this.loaded = $.Deferred();
        this.cmapSrcs = {};
        this._initColormaps();

        this._buildShell();

        var retinaScale = window.devicePixelRatio || 1;
        this.renderer = new THREE.WebGLRenderer({
            alpha: true,
            antialias: retinaScale === 1,
            preserveDrawingBuffer: true,
            canvas: this.canvasEl,
        });
        this.renderer.setClearColor(new THREE.Color(0x08090c), 1);
        this.renderer.sortObjects = true;

        this.camera = new THREE.PerspectiveCamera(SURFACE_FOV, 1.0, 1.0, 1000.0);
        this.camera.up.set(0, 0, 1);
        this.camera.position.set(0, -400, 0);
        this.lights = [
            new THREE.DirectionalLight(0xffffff, 1.0),
            new THREE.DirectionalLight(0xffffff, 0.0),
        ];
        this.lights[0].position.set(0, 0, 1);
        this.lights[1].position.set(-1, 1, Math.SQRT2).normalize();
        for (var li = 0; li < this.lights.length; li++) {
            this.lights[li].target = this.camera;
            this.camera.add(this.lights[li]);
        }

        // One mriview.Surface + THREE.Scene + surfmap per unique subject.
        this.surfaces = {};
        this.scenes = {};
        this.surfmaps = {};
        this._surfLighting = {};
        window.subjects = this.surfaces;

        var self = this;
        var surfacePromises = [];
        for (var sname in opts.subjects) {
            (function (subjName, ctmUrl) {
                var sur = new mriview.Surface(ctmUrl);
                sur.subject = subjName;
                sur.viewer = self;
                sur.addEventListener("lighting", function (evt) {
                    self._surfLighting[subjName] = evt.topleft;
                });
                sur.addEventListener("update", function () {
                    self.schedule();
                });
                self.surfaces[subjName] = sur;

                var scene = new THREE.Scene();
                scene.add(sur.object);
                self.scenes[subjName] = scene;
                surfacePromises.push(sur.loaded);
                surfacePromises.push(self._fetchSurfmap(subjName));
            })(sname, opts.subjects[sname]);
        }

        this.panels = [];
        this.viewers = this.panels;
        var panelPromises = [];
        for (var pi = 0; pi < opts.panels.length; pi++) {
            var pcfg = opts.panels[pi];
            var targetContainer =
                pcfg.is_reference && this.refPaneEl
                    ? this.refPaneEl
                    : this.gridPaneEl;
            var pv = new PanelView(this, pi, pcfg, targetContainer);
            this.panels.push(pv);
            panelPromises.push(pv.loaded);
        }

        this.yokeController = new module.YokeController(this.panels);
        this.yokeController.setEnabled(this.yokeEnabled);
        this._syncToolbarUI();
        this._initMovieUI();
        this._bindHotkeys();
        this._resizeCanvas();

        window.addEventListener("resize", function () {
            self._resizeCanvas();
            self.schedule();
        });
        if (typeof ResizeObserver !== "undefined") {
            this._stageResizeObserver = new ResizeObserver(function () {
                self._resizeCanvas();
                self.schedule();
            });
            this._stageResizeObserver.observe(this.stageEl);
        }

        $.when
            .apply($, surfacePromises.concat(panelPromises))
            .done(function () {
                $("#dataload").hide();
                self._discoverCustomOverlayLayers();
                self._resizeCanvas();
                for (var i = 0; i < self.panels.length; i++) {
                    self.panels[i].resetCamera(45, 75, 0);
                    self.panels[i]._syncColorbarUI();
                }
                self.loaded.resolve();
                self.schedule();
            });
    }

    MultiViewer.prototype._discoverCustomOverlayLayers = function () {
        if (!this.ovGroupEl) return;
        var self = this;
        var seen = { rois: true, sulci: true };
        var existing = this.ovGroupEl.querySelectorAll("input[data-layer-name]");
        for (var k = 0; k < existing.length; k++) {
            seen[existing[k].getAttribute("data-layer-name")] = true;
        }
        var extra = [];
        for (var sname in this.surfaces) {
            var surf = this.surfaces[sname];
            if (!surf || !surf.svg || !surf.svg.layers) continue;
            for (var lname in surf.svg.layers) {
                if (!seen[lname]) {
                    seen[lname] = true;
                    extra.push(lname);
                }
            }
        }
        extra.sort();
        for (var i = 0; i < extra.length; i++) {
            (function (layerName) {
                var lbl = document.createElement("label");
                lbl.className = "mv-tb-label";
                var chk = document.createElement("input");
                chk.type = "checkbox";
                chk.setAttribute("data-layer-name", layerName);
                chk.checked = !!self.overlaysVisible[layerName];
                chk.addEventListener("change", function () {
                    self.overlaysVisible[layerName] = chk.checked;
                    self.schedule();
                });
                lbl.appendChild(chk);
                lbl.appendChild(document.createTextNode(layerName));
                if (self.labelChk && self.labelChk.parentNode) {
                    self.ovGroupEl.insertBefore(lbl, self.labelChk.parentNode);
                } else {
                    self.ovGroupEl.appendChild(lbl);
                }
            })(extra[i]);
        }
    };

    MultiViewer.prototype._initColormaps = function () {
        var self = this;
        window.colormaps = window.colormaps || {};
        var $tmp = $("<div>").html($("#mriview_html").html());
        $tmp.find(".cmap img").each(function () {
            var name = this.parentNode.id;
            var imgEl = this;
            var tex = new THREE.Texture(imgEl);
            tex.minFilter = THREE.LinearFilter;
            tex.magFilter = THREE.LinearFilter;
            tex.premultiplyAlpha = true;
            tex.flipY = true;
            if (imgEl.complete) {
                tex.needsUpdate = true;
            } else {
                imgEl.onload = function () {
                    tex.needsUpdate = true;
                    if (self.panels) {
                        for (var i = 0; i < self.panels.length; i++) {
                            self.panels[i]._syncColorbarUI();
                        }
                    }
                    self.schedule();
                };
            }
            window.colormaps[name] = tex;
            self.cmapSrcs[name] = imgEl.src;
        });
    };

    MultiViewer.prototype._fetchSurfmap = function (subjName) {
        var self = this;
        var dfd = $.Deferred();
        var xhr = new XMLHttpRequest();
        xhr.open("GET", "surfmap/" + encodeURIComponent(subjName) + ".bin", true);
        xhr.responseType = "arraybuffer";
        xhr.onload = function () {
            if (xhr.status >= 200 && xhr.status < 300 && xhr.response) {
                try {
                    self.surfmaps[subjName] = module.parseSurfmap(xhr.response);
                } catch (e) {
                    console.warn("[multiview] surfmap parse failed:", subjName, e);
                }
            }
            dfd.resolve();
        };
        xhr.onerror = function () {
            dfd.resolve();
        };
        xhr.send();
        return dfd;
    };

    MultiViewer.prototype._buildShell = function () {
        var self = this;
        this.toolbarEl = document.createElement("div");
        this.toolbarEl.id = "mv-toolbar";

        function group() {
            var g = document.createElement("div");
            g.className = "mv-tb-group";
            self.toolbarEl.appendChild(g);
            return g;
        }
        function btn(parent, text, title, onClick) {
            var b = document.createElement("button");
            b.className = "mv-btn";
            b.textContent = text;
            if (title) b.title = title;
            b.addEventListener("click", onClick);
            parent.appendChild(b);
            return b;
        }

        // Yoke & Cursor Sync group
        var gSync = group();
        this.yokeBtn = btn(gSync, "Yoke: ON", "Toggle synchronized rotation/zoom/unfold (y)", function () {
            self.setYoke(!self.yokeEnabled);
        });
        btn(gSync, "Sync Now", "Match all panels to active panel", function () {
            self.yokeController._broadcast(self.activePanelIdx);
        });
        this.cursorBtn = btn(
            gSync,
            "Cursor Sync: ON",
            "Toggle cross-subject cursor mapping (k)",
            function () {
                self.setSyncCursor(!self.syncCursor);
            }
        );
        this.modeBadgeEl = document.createElement("span");
        this.modeBadgeEl.className = "mv-badge-mode";
        var mode = (viewopts && viewopts.mapping_mode) || "same_subject";
        if (mode === "freesurfer") {
            this.modeBadgeEl.textContent =
                "FS sphere (" + (viewopts.hub_subject || "hub") + ")";
        } else if (mode === "partial_freesurfer") {
            this.modeBadgeEl.textContent = "Partial FS sphere";
            this.modeBadgeEl.className += " mv-badge-mode-warn";
        } else if (mode === "same_subject") {
            this.modeBadgeEl.textContent = "Same subject";
        } else {
            this.modeBadgeEl.textContent = "3D fallback";
            this.modeBadgeEl.className += " mv-badge-mode-warn";
        }
        gSync.appendChild(this.modeBadgeEl);

        // Morph / Surface group
        var gMorph = group();
        btn(gMorph, "Fold", "Folded surface (r)", function () {
            self.setMix(0);
        });
        btn(gMorph, "Inflate", "Inflated surface (i)", function () {
            self.setInflateMode();
        });
        btn(gMorph, "Flat", "Flatmap surface (f)", function () {
            self.setFlatMode();
        });
        var unfoldLbl = document.createElement("label");
        unfoldLbl.className = "mv-tb-label";
        unfoldLbl.textContent = "Unfold";
        this.mixSlider = document.createElement("input");
        this.mixSlider.type = "range";
        this.mixSlider.min = "0";
        this.mixSlider.max = "1";
        this.mixSlider.step = "0.01";
        this.mixSlider.value = "0";
        this.mixSlider.className = "mv-range";
        this.mixSlider.addEventListener("input", function () {
            self.setMix(parseFloat(self.mixSlider.value));
        });
        unfoldLbl.appendChild(this.mixSlider);
        gMorph.appendChild(unfoldLbl);

        var bumpyLbl = document.createElement("label");
        bumpyLbl.className = "mv-tb-label";
        this.bumpyChk = document.createElement("input");
        this.bumpyChk.type = "checkbox";
        this.bumpyChk.checked = viewopts.bumpy_flatmap == "true";
        this.bumpyChk.addEventListener("change", function () {
            if (self.yokeEnabled) {
                for (var i = 0; i < self.panels.length; i++) {
                    self.panels[i].bumpyflat = self.bumpyChk.checked;
                }
            } else if (self.panels[self.activePanelIdx]) {
                self.panels[self.activePanelIdx].bumpyflat = self.bumpyChk.checked;
            }
            self.schedule();
        });
        bumpyLbl.appendChild(this.bumpyChk);
        bumpyLbl.appendChild(document.createTextNode("Bumpy"));
        gMorph.appendChild(bumpyLbl);

        var depthLbl = document.createElement("label");
        depthLbl.className = "mv-tb-label";
        depthLbl.textContent = "Depth";
        this.depthSlider = document.createElement("input");
        this.depthSlider.type = "range";
        this.depthSlider.min = "0";
        this.depthSlider.max = "1";
        this.depthSlider.step = "0.05";
        this.depthSlider.value = "0.5";
        this.depthSlider.className = "mv-range";
        this.depthSlider.addEventListener("input", function () {
            var val = parseFloat(self.depthSlider.value);
            if (self.yokeEnabled) {
                for (var i = 0; i < self.panels.length; i++) {
                    self.panels[i].thickmix = val;
                }
            } else if (self.panels[self.activePanelIdx]) {
                self.panels[self.activePanelIdx].thickmix = val;
            }
            self.schedule();
        });
        depthLbl.appendChild(this.depthSlider);
        gMorph.appendChild(depthLbl);

        // View presets
        var gView = group();
        this.presetSelect = document.createElement("select");
        this.presetSelect.className = "mv-select";
        var presets = [
            ["", "View presets..."],
            ["reset", "Reset (default)"],
            ["dorsal", "Dorsal"],
            ["ventral", "Ventral"],
            ["left", "Left lateral"],
            ["right", "Right lateral"],
            ["anterior", "Anterior"],
            ["posterior", "Posterior"],
            ["flat", "Flatmap 2D"],
        ];
        for (var pi = 0; pi < presets.length; pi++) {
            var opt = document.createElement("option");
            opt.value = presets[pi][0];
            opt.textContent = presets[pi][1];
            this.presetSelect.appendChild(opt);
        }
        this.presetSelect.addEventListener("change", function () {
            var val = self.presetSelect.value;
            if (val) {
                self.applyViewPreset(val);
                self.presetSelect.value = "";
            }
        });
        gView.appendChild(this.presetSelect);

        // Overlays & UI toggles
        var gOv = group();
        this.ovGroupEl = gOv;
        function addChk(label, checked, onChange) {
            var l = document.createElement("label");
            l.className = "mv-tb-label";
            var c = document.createElement("input");
            c.type = "checkbox";
            c.checked = !!checked;
            c.addEventListener("change", function () {
                onChange(c.checked);
            });
            l.appendChild(c);
            l.appendChild(document.createTextNode(label));
            gOv.appendChild(l);
            return c;
        }
        this.roiChk = addChk("ROIs", !!this.overlaysVisible.rois, function (on) {
            self.overlaysVisible.rois = on;
            self.schedule();
        });
        this.sulciChk = addChk("Sulci", !!this.overlaysVisible.sulci, function (on) {
            self.overlaysVisible.sulci = on;
            self.schedule();
        });
        this.labelChk = addChk("Labels", this.labelsVisible, function (on) {
            self.labelsVisible = on;
            self.schedule();
        });
        this.cbarChk = addChk("Colorbars", this.showColorbars, function (on) {
            self.showColorbars = on;
            for (var i = 0; i < self.panels.length; i++) {
                self.panels[i]._syncColorbarUI();
            }
        });

        // Movie group (hidden unless any panel has >1 frame)
        this.movieGroupEl = group();
        this.movieGroupEl.className = "mv-tb-group mv-movie-group";
        this.playBtn = btn(this.movieGroupEl, "Play", "Play / pause movie (Space)", function () {
            self.togglePlay();
        });
        this.frameSlider = document.createElement("input");
        this.frameSlider.type = "range";
        this.frameSlider.min = "0";
        this.frameSlider.max = "1";
        this.frameSlider.step = "0.05";
        this.frameSlider.value = "0";
        this.frameSlider.className = "mv-range";
        this.frameSlider.addEventListener("input", function () {
            self.setFrame(parseFloat(self.frameSlider.value));
        });
        this.movieGroupEl.appendChild(this.frameSlider);

        // Export & Help
        var gActions = group();
        btn(gActions, "Save PNG", "Save multi-viewer screenshot (Shift+S)", function () {
            self.saveIMG();
        });
        btn(gActions, "?", "Keyboard shortcuts (h)", function () {
            self.toggleHelp();
        });

        document.body.appendChild(this.toolbarEl);

        // Stage + Canvas + Layout
        this.stageEl = document.createElement("div");
        this.stageEl.id = "mv-stage";

        this.canvasEl = document.createElement("canvas");
        this.canvasEl.id = "mv-canvas";
        this.stageEl.appendChild(this.canvasEl);

        this.layoutEl = document.createElement("div");
        this.layoutEl.id = "mv-layout";
        var refPos = this.opts.referencePosition || "none";
        var hasRefPanel =
            this.opts.panels.some(function (p) {
                return p.is_reference;
            }) &&
            (refPos === "top" || refPos === "left");

        if (hasRefPanel) {
            this.layoutEl.className =
                refPos === "left" ? "mv-layout-left" : "mv-layout-top";
            this.refPaneEl = document.createElement("div");
            this.refPaneEl.id = "mv-ref-pane";
            this.splitterEl = document.createElement("div");
            this.splitterEl.id = "mv-splitter";
            this.layoutEl.appendChild(this.refPaneEl);
            this.layoutEl.appendChild(this.splitterEl);
            this._bindSplitter(refPos);
        } else {
            this.layoutEl.className = "mv-layout-grid";
            this.refPaneEl = null;
        }

        this.gridPaneEl = document.createElement("div");
        this.gridPaneEl.id = "mv-grid-pane";
        this.gridPaneEl.style.gridTemplateRows =
            "repeat(" + this.opts.nrows + ", minmax(0, 1fr))";
        this.gridPaneEl.style.gridTemplateColumns =
            "repeat(" + this.opts.ncols + ", minmax(0, 1fr))";
        this.layoutEl.appendChild(this.gridPaneEl);

        this.stageEl.appendChild(this.layoutEl);
        document.body.appendChild(this.stageEl);

        this._buildHelpModal();
    };

    MultiViewer.prototype._bindSplitter = function (refPos) {
        var self = this;
        var dragging = false;
        this.splitterEl.addEventListener("mousedown", function (e) {
            e.preventDefault();
            dragging = true;
        });
        window.addEventListener("mousemove", function (e) {
            if (!dragging) return;
            var sr = self.stageEl.getBoundingClientRect();
            if (refPos === "left") {
                var pct = clamp(
                    ((e.clientX - sr.left) / Math.max(1, sr.width)) * 100,
                    18,
                    75
                );
                self.refPaneEl.style.flexBasis = pct.toFixed(1) + "%";
            } else {
                var pctY = clamp(
                    ((e.clientY - sr.top) / Math.max(1, sr.height)) * 100,
                    18,
                    75
                );
                self.refPaneEl.style.flexBasis = pctY.toFixed(1) + "%";
            }
            self._resizeCanvas();
            self.schedule();
        });
        window.addEventListener(
            "mouseup",
            function () {
                dragging = false;
            },
            true
        );
        window.addEventListener("blur", function () {
            dragging = false;
        });
    };

    MultiViewer.prototype._buildHelpModal = function () {
        this.helpModalEl = document.createElement("div");
        this.helpModalEl.id = "mv-help-modal";
        this.helpModalEl.innerHTML =
            "<h4>Multi-Viewer Shortcuts</h4>" +
            "<table>" +
            "<tr><td>Drag</td><td>Rotate brain (pan when flat)</td></tr>" +
            "<tr><td>Shift + Drag</td><td>Pan</td></tr>" +
            "<tr><td>Wheel / Pinch</td><td>Zoom</td></tr>" +
            "<tr><td>Click</td><td>Pick vertex &amp; sync across subjects</td></tr>" +
            "<tr><td>Double-click</td><td>Maximize / restore panel</td></tr>" +
            "<tr><td>r / i / f</td><td>Fold / Inflate / Flatmap</td></tr>" +
            "<tr><td>t</td><td>Reset camera</td></tr>" +
            "<tr><td>y</td><td>Toggle yoke</td></tr>" +
            "<tr><td>k</td><td>Toggle cursor sync</td></tr>" +
            "<tr><td>Shift + L / R</td><td>Toggle left / right hemisphere</td></tr>" +
            "<tr><td>p / u</td><td>Step cortical depth (+/-)</td></tr>" +
            "<tr><td>l</td><td>Toggle ROI labels</td></tr>" +
            "<tr><td>c</td><td>Toggle colorbars</td></tr>" +
            "<tr><td>o</td><td>Toggle data opacity</td></tr>" +
            "<tr><td>+ / -</td><td>Next / previous dataset</td></tr>" +
            "<tr><td>Space</td><td>Play / pause 4D timeseries</td></tr>" +
            "<tr><td>Esc</td><td>Clear cursor / exit maximize</td></tr>" +
            "<tr><td>Shift + S</td><td>Save screenshot PNG</td></tr>" +
            "</table>";
        document.body.appendChild(this.helpModalEl);
    };

    MultiViewer.prototype.toggleHelp = function () {
        var visible = this.helpModalEl.style.display === "block";
        this.helpModalEl.style.display = visible ? "none" : "block";
    };

    MultiViewer.prototype._initMovieUI = function () {
        var maxLen = 0;
        for (var i = 0; i < this.panels.length; i++) {
            var list = this.panels[i].dataviewsList || [];
            for (var j = 0; j < list.length; j++) {
                var dv = list[j];
                if (dv && dv.frames > 1) {
                    var dur = dv.frames / (dv.rate || 1);
                    if (dur > maxLen) {
                        maxLen = dur;
                    }
                }
            }
        }
        if (maxLen > 0) {
            this.frameSlider.max = String(maxLen);
            this.movieGroupEl.style.display = "flex";
        }
    };

    MultiViewer.prototype._bindHotkeys = function () {
        var self = this;
        window.addEventListener("keydown", function (e) {
            if (
                e.ctrlKey ||
                e.metaKey ||
                e.altKey ||
                (e.target &&
                    (e.target.tagName === "INPUT" || e.target.tagName === "SELECT"))
            ) {
                return;
            }
            if (e.key === "r") {
                self.setMix(0);
            } else if (e.key === "i") {
                self.setInflateMode();
            } else if (e.key === "f") {
                self.setFlatMode();
            } else if (e.key === "t") {
                self.applyViewPreset("reset");
            } else if (e.key === "y") {
                self.setYoke(!self.yokeEnabled);
            } else if (e.key === "k") {
                self.setSyncCursor(!self.syncCursor);
            } else if (e.key === "L" && e.shiftKey) {
                var refL = self.panels[self.activePanelIdx];
                var nextL = refL ? !refL.leftvis : false;
                for (var li = 0; li < self.panels.length; li++) {
                    if (self.yokeEnabled || li === self.activePanelIdx) {
                        self.panels[li].leftvis = nextL;
                    }
                }
                self.schedule();
            } else if (e.key === "R" && e.shiftKey) {
                var refR = self.panels[self.activePanelIdx];
                var nextR = refR ? !refR.rightvis : false;
                for (var ri = 0; ri < self.panels.length; ri++) {
                    if (self.yokeEnabled || ri === self.activePanelIdx) {
                        self.panels[ri].rightvis = nextR;
                    }
                }
                self.schedule();
            } else if (e.key === "p" || e.key === "u") {
                var step = e.key === "p" ? 0.1 : -0.1;
                var refD = self.panels[self.activePanelIdx];
                var nextD = clamp((refD ? refD.thickmix : 0.5) + step, 0, 1);
                if (self.depthSlider) {
                    self.depthSlider.value = String(nextD);
                }
                for (var di = 0; di < self.panels.length; di++) {
                    if (self.yokeEnabled || di === self.activePanelIdx) {
                        self.panels[di].thickmix = nextD;
                    }
                }
                self.schedule();
            } else if (e.key === "l") {
                self.labelsVisible = !self.labelsVisible;
                self.labelChk.checked = self.labelsVisible;
                self.schedule();
            } else if (e.key === "c") {
                self.showColorbars = !self.showColorbars;
                self.cbarChk.checked = self.showColorbars;
                for (var i = 0; i < self.panels.length; i++) {
                    self.panels[i]._syncColorbarUI();
                }
            } else if (e.key === "o") {
                var p = self.panels[self.activePanelIdx];
                var nextAlpha = p && p.dataAlpha > 0 ? 0.0 : 1.0;
                for (var j = 0; j < self.panels.length; j++) {
                    if (self.yokeEnabled || j === self.activePanelIdx) {
                        self.panels[j].dataAlpha = nextAlpha;
                    }
                }
                self.schedule();
            } else if (e.key === "+" || e.key === "=") {
                self._cycleDataset(1);
            } else if (e.key === "-") {
                self._cycleDataset(-1);
            } else if (e.key === " ") {
                if (self.movieGroupEl.style.display !== "none") {
                    e.preventDefault();
                    self.togglePlay();
                }
            } else if (e.key === "h") {
                self.toggleHelp();
            } else if (e.key === "Escape") {
                if (self.maximizedIdx !== null) {
                    self.toggleMaximize(self.maximizedIdx);
                } else {
                    for (var k = 0; k < self.panels.length; k++) {
                        self.panels[k].clearMarker();
                    }
                    self.schedule();
                }
            } else if (e.key === "S" && e.shiftKey) {
                self.saveIMG();
            }
        });
    };

    MultiViewer.prototype._cycleDataset = function (dir) {
        var targets = this.yokeEnabled
            ? this.panels
            : [this.panels[this.activePanelIdx]];
        for (var i = 0; i < targets.length; i++) {
            var p = targets[i];
            if (!p || p.dataviewsList.length <= 1) continue;
            var cur = p.dataviewsList.indexOf(p.active);
            var nxt = (cur + dir).mod(p.dataviewsList.length);
            p.setData(p.dataviewsList[nxt].name);
        }
    };

    MultiViewer.prototype._syncToolbarUI = function () {
        this.yokeBtn.textContent = this.yokeEnabled ? "Yoke: ON" : "Yoke: OFF";
        this.yokeBtn.className =
            "mv-btn" + (this.yokeEnabled ? " mv-btn-active" : "");
        this.cursorBtn.textContent = this.syncCursor
            ? "Cursor Sync: ON"
            : "Cursor Sync: OFF";
        this.cursorBtn.className =
            "mv-btn" + (this.syncCursor ? " mv-btn-active" : "");
    };

    MultiViewer.prototype.setActivePanel = function (idx) {
        this.activePanelIdx = idx;
        for (var i = 0; i < this.panels.length; i++) {
            if (i === idx) {
                this.panels[i].el.classList.add("mv-active");
            } else {
                this.panels[i].el.classList.remove("mv-active");
            }
        }
        var active = this.panels[idx];
        if (active) {
            if (this.mixSlider) this.mixSlider.value = String(active.mix);
            if (this.bumpyChk) this.bumpyChk.checked = !!active.bumpyflat;
            if (this.depthSlider) this.depthSlider.value = String(active.thickmix);
        }
    };

    MultiViewer.prototype.setYoke = function (enabled) {
        this.yokeEnabled = !!enabled;
        this.yokeController.setEnabled(this.yokeEnabled);
        this._syncToolbarUI();
        if (this.yokeEnabled && this.panels.length > 1) {
            this.yokeController._broadcast(this.activePanelIdx);
        }
    };

    MultiViewer.prototype.setSyncCursor = function (enabled) {
        this.syncCursor = !!enabled;
        this._syncToolbarUI();
    };

    MultiViewer.prototype._anyFlatmap = function () {
        for (var i = 0; i < this.panels.length; i++) {
            if (this.panels[i].hasFlatmap && this.panels[i].hasFlatmap()) return true;
        }
        return false;
    };

    MultiViewer.prototype.setInflateMode = function () {
        if (this.yokeEnabled) {
            if (this.yokeController) this.yokeController._propagating = true;
            try {
                for (var i = 0; i < this.panels.length; i++) {
                    this.panels[i].setCanonicalUnfold(1.0);
                }
            } finally {
                if (this.yokeController) this.yokeController._propagating = false;
            }
        } else if (this.panels[this.activePanelIdx]) {
            this.panels[this.activePanelIdx].setCanonicalUnfold(1.0);
        }
        var cur = this.panels[this.activePanelIdx];
        if (cur && this.mixSlider) {
            this.mixSlider.value = String(this._anyFlatmap() ? 0.5 : 1.0);
        }
        this.schedule();
    };

    MultiViewer.prototype.setFlatMode = function () {
        if (this.yokeEnabled) {
            if (this.yokeController) this.yokeController._propagating = true;
            try {
                for (var i = 0; i < this.panels.length; i++) {
                    this.panels[i].setCanonicalUnfold(2.0);
                }
            } finally {
                if (this.yokeController) this.yokeController._propagating = false;
            }
        } else if (this.panels[this.activePanelIdx]) {
            this.panels[this.activePanelIdx].setCanonicalUnfold(2.0);
        }
        if (this.mixSlider) {
            this.mixSlider.value = "1";
        }
        this.schedule();
    };

    MultiViewer.prototype.setMix = function (mix) {
        mix = clamp(mix, 0, 1);
        this.mixSlider.value = String(mix);
        var anyFlat = this._anyFlatmap();
        if (this.yokeEnabled) {
            var u = anyFlat ? 2.0 * mix : mix;
            if (this.yokeController) this.yokeController._propagating = true;
            try {
                for (var i = 0; i < this.panels.length; i++) {
                    if (!anyFlat || !this.panels[i].hasFlatmap || this.panels[i].hasFlatmap()) {
                        this.panels[i].setMix(mix);
                        if (this.panels[i].hasFlatmap && !this.panels[i].hasFlatmap()) {
                            this.panels[i].setCanonicalUnfold(u);
                        }
                    } else {
                        this.panels[i].setCanonicalUnfold(u);
                    }
                }
            } finally {
                if (this.yokeController) this.yokeController._propagating = false;
            }
        } else if (this.panels[this.activePanelIdx]) {
            this.panels[this.activePanelIdx].setMix(mix);
        }
        this.schedule();
    };

    MultiViewer.prototype.applyViewPreset = function (preset) {
        var az = 45,
            alt = 75,
            mix = 0;
        if (preset === "dorsal") {
            az = 180;
            alt = 0.1;
            mix = 0;
        } else if (preset === "ventral") {
            az = 0;
            alt = 179.9;
            mix = 0;
        } else if (preset === "left") {
            az = 90;
            alt = 90;
            mix = 0;
        } else if (preset === "right") {
            az = 270;
            alt = 90;
            mix = 0;
        } else if (preset === "anterior") {
            az = 0;
            alt = 90;
            mix = 0;
        } else if (preset === "posterior") {
            az = 180;
            alt = 90;
            mix = 0;
        } else if (preset === "flat") {
            az = undefined;
            alt = undefined;
            mix = 1;
        }
        this.mixSlider.value = String(mix);
        var targets = this.yokeEnabled
            ? this.panels
            : [this.panels[this.activePanelIdx]];
        if (this.yokeController) this.yokeController._propagating = true;
        try {
            for (var i = 0; i < targets.length; i++) {
                if (targets[i]) targets[i].resetCamera(az, alt, mix);
            }
        } finally {
            if (this.yokeController) this.yokeController._propagating = false;
        }
    };

    MultiViewer.prototype.setCamera = function (azimuth, altitude, radius, panelIdx) {
        var idx =
            panelIdx !== undefined && panelIdx !== null
                ? panelIdx
                : this.activePanelIdx;
        var p = this.panels[idx];
        if (!p) return false;
        if (azimuth !== undefined && azimuth !== null) p.controls.setAzimuth(azimuth);
        if (altitude !== undefined && altitude !== null) p.controls.setAltitude(altitude);
        if (radius !== undefined && radius !== null) p.controls.setRadius(radius);
        if (this.yokeEnabled && this.yokeController) {
            this.yokeController._broadcast(idx);
        }
        this.schedule();
        return true;
    };

    MultiViewer.prototype.toggleMaximize = function (idx) {
        if (this.maximizedIdx === idx) {
            this.maximizedIdx = null;
            for (var i = 0; i < this.panels.length; i++) {
                this.panels[i].el.classList.remove("mv-maximized");
                this.panels[i].el.classList.remove("mv-hidden");
                this.panels[i].maxBtnEl.textContent = "\u2922";
            }
        } else {
            this.maximizedIdx = idx;
            for (var j = 0; j < this.panels.length; j++) {
                if (j === idx) {
                    this.panels[j].el.classList.add("mv-maximized");
                    this.panels[j].el.classList.remove("mv-hidden");
                    this.panels[j].maxBtnEl.textContent = "\u2715";
                } else {
                    this.panels[j].el.classList.remove("mv-maximized");
                    this.panels[j].el.classList.add("mv-hidden");
                }
            }
        }
        this.setActivePanel(idx);
        this.schedule();
    };

    MultiViewer.prototype.togglePlay = function () {
        this._playing = !this._playing;
        this.playBtn.textContent = this._playing ? "Pause" : "Play";
        if (this._playing) {
            this._playStart = Date.now() - this._playFrame * 1000;
            for (var i = 0; i < this.panels.length; i++) {
                var dv = this.panels[i].active;
                if (dv && dv.loadRest) dv.loadRest();
            }
            this.schedule();
        }
    };

    MultiViewer.prototype.setFrame = function (sec) {
        this._playFrame = sec;
        this.frameSlider.value = String(sec);
        for (var i = 0; i < this.panels.length; i++) {
            var dv = this.panels[i].active;
            if (dv && dv.frames > 1) {
                if (dv.loadRest) dv.loadRest();
                dv.setFrame(sec);
                this.panels[i]._updatePickedReadout();
            }
        }
        this.schedule();
    };

    MultiViewer.prototype._resizeCanvas = function () {
        var r = this.stageEl.getBoundingClientRect();
        var w = Math.max(1, Math.floor(r.width));
        var h = Math.max(1, Math.floor(r.height));
        if (this._stageW === w && this._stageH === h) return;
        this._stageW = w;
        this._stageH = h;
        this.renderer.setSize(w, h, false);
        this.canvasEl.style.width = w + "px";
        this.canvasEl.style.height = h + "px";
    };

    MultiViewer.prototype.schedule = function () {
        if (!this._scheduled) {
            this._scheduled = true;
            var self = this;
            requestAnimationFrame(function () {
                self.draw();
            });
        }
    };

    MultiViewer.prototype._syncLightsForSurface = function (surf) {
        var topleft = this._surfLighting[surf.subject];
        if (topleft === undefined) topleft = surf._topleft_lighting || 0;
        this.lights[0].intensity = 1.0 - topleft;
        this.lights[1].intensity = topleft;
    };

    MultiViewer.prototype._applyOverlayVisibility = function (surf, viewW, viewH) {
        if (!surf.svg || surf.svg.loaded.state() !== "resolved") return;
        for (var lname in surf.svg.layers) {
            var layer = surf.svg.layers[lname];
            var wantLayer = !!this.overlaysVisible[lname];
            if (layer.showhide() !== wantLayer) {
                layer.showhide(wantLayer);
            }
            var wantLabels =
                this.labelsVisible &&
                (!!this.labelLayers[lname] ||
                    (wantLayer && this.labelLayers[lname] === undefined));
            if (layer.labels && layer.labels.showhide() !== wantLabels) {
                layer.labels.showhide(wantLabels);
            }
        }
        if (this.labelsVisible) {
            surf.svg.resize(
                Math.max(2, Math.floor(viewW)),
                Math.max(2, Math.floor(viewH))
            );
        }
    };

    MultiViewer.prototype._syncSurfaceMarker = function (surf, panel) {
        if (!surf.picker) return;
        if (!panel.marker) {
            for (var hi = 0; hi < surf.picker.axes.length; hi++) {
                surf.picker.axes[hi].group.visible = false;
            }
            return;
        }
        var m = panel.marker;
        var color = m.isSource ? 0x22d3ee : 0xffffff;
        var ax = surf.picker.axes.length === 1 ? surf.picker.axes[0] : null;
        if (!ax) {
            surf.picker.addMarker(m.hemi, m.ptidx, false, color);
            ax = surf.picker.axes[0];
        } else {
            ax.group.visible = true;
            if (ax.hemi !== m.hemi) {
                surf.picker.markers[ax.hemi].remove(ax.group);
                surf.picker.markers[m.hemi].add(ax.group);
                ax.hemi = m.hemi;
            }
            ax.idx = m.ptidx;
            ax.axes.material.color.setHex(color);
        }
        surf.picker.apply(panel.active);
        surf.picker.setMix({
            mix: panel.mix,
            flat: surf._flat,
            thickmix: panel.thickmix,
        });
    };

    MultiViewer.prototype.applyPanelToSurface = function (panel, viewW, viewH) {
        var surf = this.surfaces[panel.subject];
        if (!surf || surf.loaded.state() !== "resolved") return null;

        surf.setBumpyFlat(panel.bumpyflat);
        if (
            surf.uniforms.surfmix.value !== panel.mix ||
            surf.uniforms.thickmix.value !== panel.thickmix
        ) {
            surf.uniforms.thickmix.value = panel.thickmix;
            surf.setMix(panel.mix);
        } else {
            surf._autoLighting();
        }
        surf.uniforms.dataAlpha.value = panel.dataAlpha;
        surf.setLeftVis(panel.leftvis);
        surf.setRightVis(panel.rightvis);
        this._syncLightsForSurface(surf);
        this._applyOverlayVisibility(surf, viewW, viewH);

        var dv = panel.active;
        if (dv) {
            if (!surf.shaders[dv.uuid]) {
                surf.init(dv);
            }
            if (dv.vertex && dv._vertexAttribs) {
                for (var aname in dv._vertexAttribs) {
                    var pair = dv._vertexAttribs[aname];
                    surf.hemis.left.attributes[aname] = pair[0];
                    surf.hemis.right.attributes[aname] = pair[1];
                }
            }
            surf.apply(dv);
        }
        this._syncSurfaceMarker(surf, panel);
        return surf;
    };

    MultiViewer.prototype._prepareSceneCamera = function (scene, aspect, panel) {
        if (this.camera.parent !== scene) {
            scene.add(this.camera);
        }
        panel.controls.update(this.camera);
        this.camera.aspect = aspect;
        this.camera.updateProjectionMatrix();
        this.camera.updateMatrixWorld(true);
        this.camera.matrixWorldInverse.getInverse(this.camera.matrixWorld);
    };

    MultiViewer.prototype.draw = function () {
        this._scheduled = false;
        this._resizeCanvas();

        if (this._playing) {
            var sec = (Date.now() - this._playStart) / 1000;
            var maxLen = parseFloat(this.frameSlider.max) || 1;
            if (sec >= maxLen) {
                sec = sec % maxLen;
                this._playStart = Date.now() - sec * 1000;
            }
            this.setFrame(sec);
        }

        var stageRect = this.stageEl.getBoundingClientRect();
        var stageW = Math.max(1, Math.floor(stageRect.width));
        var stageH = Math.max(1, Math.floor(stageRect.height));

        this.renderer.enableScissorTest(false);
        this.renderer.setViewport(0, 0, stageW, stageH);
        this.renderer.setClearColor(0x08090c, 1);
        this.renderer.clear(true, true, true);

        for (var i = 0; i < this.panels.length; i++) {
            var panel = this.panels[i];
            if (this.maximizedIdx !== null && this.maximizedIdx !== i) continue;
            var r = panel.el.getBoundingClientRect();
            if (r.width < 2 || r.height < 2) continue;

            var surf = this.surfaces[panel.subject];
            var scene = this.scenes[panel.subject];
            if (
                !surf ||
                !scene ||
                surf.loaded.state() !== "resolved" ||
                !panel.active ||
                panel.active.loaded.state() !== "resolved"
            ) {
                continue;
            }

            panel.loadMsgEl.style.display = "none";
            panel.ensureBaseFraming(r.width / r.height);
            this._prepareSceneCamera(scene, r.width / r.height, panel);

            this.applyPanelToSurface(panel, r.width, r.height);
            if (surf.prerender) {
                surf.prerender(this.renderer, scene, this.camera);
            }

            var vpLeft = Math.floor(r.left - stageRect.left);
            var vpBottom = Math.floor(stageRect.bottom - r.bottom);
            var vpW = Math.max(1, Math.floor(r.width));
            var vpH = Math.max(1, Math.floor(r.height));

            this.renderer.resetGLState();
            this.renderer.setViewport(vpLeft, vpBottom, vpW, vpH);
            this.renderer.setScissor(vpLeft, vpBottom, vpW, vpH);
            this.renderer.enableScissorTest(true);
            this.renderer.clear(false, true, false);
            this.renderer.render(scene, this.camera);
        }

        this.renderer.enableScissorTest(false);
        if (this._playing) {
            this.schedule();
        }
    };

    MultiViewer.prototype._fallbackMapCTMVertex = function (
        srcSubj,
        dstSubj,
        hemi,
        srcCtmIdx
    ) {
        var srcSurf = this.surfaces[srcSubj];
        var dstSurf = this.surfaces[dstSubj];
        if (
            !srcSurf ||
            !dstSurf ||
            !srcSurf.hemis[hemi] ||
            !dstSurf.hemis[hemi] ||
            !dstSurf.picker
        ) {
            return null;
        }
        var srcPtIdx = srcSurf.hemis[hemi].indexMap[srcCtmIdx];
        if (srcPtIdx === undefined) return null;
        var pos = srcSurf.hemis[hemi].attributes.position.array;
        var sb = srcSurf.hemis[hemi].boundingBox;
        var db = dstSurf.hemis[hemi].boundingBox;
        if (!sb || !db) return null;

        function remapCoord(val, sMin, sMax, dMin, dMax) {
            var span = sMax - sMin;
            var t = span > 0 ? (val - sMin) / span : 0.5;
            return dMin + t * (dMax - dMin);
        }

        var qx = remapCoord(pos[srcPtIdx * 3], sb.min.x, sb.max.x, db.min.x, db.max.x);
        var qy = remapCoord(pos[srcPtIdx * 3 + 1], sb.min.y, sb.max.y, db.min.y, db.max.y);
        var qz = remapCoord(pos[srcPtIdx * 3 + 2], sb.min.z, sb.max.z, db.min.z, db.max.z);
        var kdt = hemi === "left" ? dstSurf.picker.lkdt : dstSurf.picker.rkdt;
        if (!kdt) return null;
        var nearest = kdt.nearest([qx, qy, qz], 1);
        if (!nearest || nearest.length === 0) return null;
        var dstPtIdx = nearest[0][0][3];
        return dstSurf.hemis[hemi].reverseIndexMap[dstPtIdx];
    };

    MultiViewer.prototype._mapCTMVertex = function (
        srcSubj,
        dstSubj,
        hemi,
        srcCtmIdx
    ) {
        if (srcSubj === dstSubj) {
            return srcCtmIdx;
        }
        var srcMap = this.surfmaps[srcSubj];
        var dstMap = this.surfmaps[dstSubj];
        if (srcMap && srcMap.hasHub && dstMap && dstMap.hasHub) {
            var toHub = srcMap.toHub[hemi];
            var fromHub = dstMap.fromHub[hemi];
            if (srcCtmIdx < toHub.length) {
                var hubIdx = toHub[srcCtmIdx];
                if (hubIdx < fromHub.length) {
                    return fromHub[hubIdx];
                }
            }
        }
        return this._fallbackMapCTMVertex(srcSubj, dstSubj, hemi, srcCtmIdx);
    };

    MultiViewer.prototype._voxelForCTMVertex = function (panel, hemi, ctmIdx) {
        var surf = this.surfaces[panel.subject];
        if (
            !surf ||
            !surf.picker ||
            !surf.hemis[hemi] ||
            !panel.active ||
            panel.active.vertex ||
            !panel.active.xfm
        ) {
            return null;
        }
        var ptidx = surf.hemis[hemi].indexMap[ctmIdx];
        if (ptidx === undefined) return null;
        var vert = mriview.get_position(
            surf.picker.posdata[hemi],
            panel.mix,
            panel.thickmix,
            ptidx
        );
        var rawXfm =
            panel.active.xfm.length === 16
                ? panel.active.xfm
                : panel.active.xfm[0];
        var mat = new THREE.Matrix4();
        mat.set.apply(mat, rawXfm);
        var vf = vert.base.clone().applyMatrix4(mat);
        return new THREE.Vector3(
            Math.round(vf.x),
            Math.round(vf.y),
            Math.round(vf.z)
        );
    };

    MultiViewer.prototype.propagatePick = function (sourceIdx, hemi, srcCtmIdx, voxel) {
        var srcPanel = this.panels[sourceIdx];
        if (!srcPanel) return;
        srcPanel.setMarker(hemi, srcCtmIdx, voxel, true);

        if (this.syncCursor) {
            for (var i = 0; i < this.panels.length; i++) {
                if (i === sourceIdx) continue;
                var dstPanel = this.panels[i];
                var dstCtmIdx = this._mapCTMVertex(
                    srcPanel.subject,
                    dstPanel.subject,
                    hemi,
                    srcCtmIdx
                );
                if (dstCtmIdx !== null && dstCtmIdx !== undefined) {
                    var dstVoxel = this._voxelForCTMVertex(dstPanel, hemi, dstCtmIdx);
                    dstPanel.setMarker(hemi, dstCtmIdx, dstVoxel, false);
                } else {
                    dstPanel.clearMarker();
                }
            }
        }

        if (this.opts.python_interface) {
            var surfmap = this.surfmaps[srcPanel.subject];
            var vertParam = srcCtmIdx;
            var fsFlag = "0";
            if (
                surfmap &&
                surfmap.ctm2fs &&
                surfmap.ctm2fs[hemi] &&
                srcCtmIdx >= 0 &&
                srcCtmIdx < surfmap.ctm2fs[hemi].length
            ) {
                vertParam = surfmap.ctm2fs[hemi][srcCtmIdx];
                fsFlag = "1";
            }
            var voxelParam = isValidVoxel(voxel)
                ? Math.round(voxel.x) +
                  "," +
                  Math.round(voxel.y) +
                  "," +
                  Math.round(voxel.z)
                : "none";
            $.get(
                "picker?voxel=" +
                    voxelParam +
                    "&vertex=" +
                    vertParam +
                    "&fs=" +
                    fsFlag +
                    "&hemi=" +
                    encodeURIComponent(hemi) +
                    "&panel=" +
                    sourceIdx +
                    "&subject=" +
                    encodeURIComponent(srcPanel.subject)
            );
        }
        this.schedule();
    };

    MultiViewer.prototype.handlePanelPick = function (sourceIdx, panelX, panelY) {
        var srcPanel = this.panels[sourceIdx];
        if (!srcPanel) return;
        var surf = this.surfaces[srcPanel.subject];
        var scene = this.scenes[srcPanel.subject];
        if (
            !surf ||
            !scene ||
            surf.loaded.state() !== "resolved" ||
            !srcPanel.active ||
            srcPanel.active.loaded.state() !== "resolved"
        ) {
            return;
        }
        var r = srcPanel.el.getBoundingClientRect();
        var ir = srcPanel.interactEl.getBoundingClientRect();
        var w = Math.max(2, Math.floor(r.width));
        var h = Math.max(2, Math.floor(r.height));
        var px = Math.max(0, Math.min(w - 1, Math.floor(panelX + (ir.left - r.left))));
        var py = Math.max(0, Math.min(h - 1, Math.floor(panelY + (ir.top - r.top))));
        this._prepareSceneCamera(scene, w / h, srcPanel);
        this.applyPanelToSurface(srcPanel, w, h);
        surf.picker.ensureSize(w, h);
        if (surf.svg) {
            surf.svg.labels.left.visible = false;
            surf.svg.labels.right.visible = false;
        }
        var res = surf.picker.pick(
            this.renderer,
            this.camera,
            px,
            py,
            false
        );
        if (surf.svg) {
            surf.svg.labels.left.visible = true;
            surf.svg.labels.right.visible = true;
        }
        this.renderer.resetGLState();

        if (!res || res === -1) {
            srcPanel.clearMarker();
            if (this.syncCursor) {
                for (var i = 0; i < this.panels.length; i++) {
                    this.panels[i].clearMarker();
                }
            }
            this.schedule();
            return;
        }

        var voxel =
            srcPanel.active && !srcPanel.active.vertex && srcPanel.active.xfm
                ? res.voxel
                : null;
        this.propagatePick(sourceIdx, res.hemi, res.vertex, voxel);
    };

    MultiViewer.prototype.handlePanelHover = function (sourceIdx, panelX, panelY) {
        var panel = this.panels[sourceIdx];
        if (!panel || !panel.active) return;
        var surf = this.surfaces[panel.subject];
        var scene = this.scenes[panel.subject];
        if (
            !surf ||
            !scene ||
            surf.loaded.state() !== "resolved" ||
            panel.active.loaded.state() !== "resolved"
        ) {
            return;
        }
        var r = panel.el.getBoundingClientRect();
        var ir = panel.interactEl.getBoundingClientRect();
        var w = Math.max(2, Math.floor(r.width));
        var h = Math.max(2, Math.floor(r.height));
        var px = Math.max(0, Math.min(w - 1, Math.floor(panelX + (ir.left - r.left))));
        var py = Math.max(0, Math.min(h - 1, Math.floor(panelY + (ir.top - r.top))));
        this._prepareSceneCamera(scene, w / h, panel);
        this.applyPanelToSurface(panel, w, h);
        surf.picker.ensureSize(w, h);
        if (surf.svg) {
            surf.svg.labels.left.visible = false;
            surf.svg.labels.right.visible = false;
        }
        var coords = surf.picker.get_vertex_index(
            this.renderer,
            this.camera,
            px,
            py
        );
        if (surf.svg) {
            surf.svg.labels.left.visible = true;
            surf.svg.labels.right.visible = true;
        }
        this.renderer.resetGLState();

        if (!coords || coords === -1) {
            panel.hoverEl.style.display = "none";
            return;
        }
        var ptidx = surf.hemis[coords.hemi].indexMap[coords.vertex];
        if (ptidx === undefined) {
            panel.hoverEl.style.display = "none";
            return;
        }
        var hoverVoxel =
            panel.active && !panel.active.vertex && panel.active.xfm
                ? coords.voxel
                : null;
        var txt = panel._formatReadout(coords.hemi, coords.vertex, ptidx, hoverVoxel);
        panel.hoverEl.textContent = txt;
        panel.hoverEl.style.display = "block";
    };

    MultiViewer.prototype.pickFSVertex = function (panelIdx, hemi, fsVertex) {
        var panel = this.panels[panelIdx];
        if (!panel) return null;
        if (hemi === "lh") hemi = "left";
        else if (hemi === "rh") hemi = "right";
        if (hemi !== "left" && hemi !== "right") return null;
        var map = this.surfmaps[panel.subject];
        if (!map) return null;
        var inv = buildFS2CTMLookup(map, hemi);
        if (!inv || fsVertex < 0 || fsVertex >= inv.length || inv[fsVertex] < 0) {
            return null;
        }
        var ctmIdx = inv[fsVertex];
        var voxel = this._voxelForCTMVertex(panel, hemi, ctmIdx);
        this.propagatePick(panelIdx, hemi, ctmIdx, voxel);
        return { panel: panelIdx, hemi: hemi, ctmIdx: ctmIdx, fsVertex: fsVertex };
    };

    MultiViewer.prototype.getImageDataURL = function (width, height) {
        var stageRect = this.stageEl.getBoundingClientRect();
        var oldW = Math.max(1, Math.floor(stageRect.width));
        var oldH = Math.max(1, Math.floor(stageRect.height));
        width = width || oldW;
        height = height || oldH;

        var outCanvas = document.createElement("canvas");
        outCanvas.width = width;
        outCanvas.height = height;
        var ctx = outCanvas.getContext("2d");
        ctx.fillStyle = "#08090c";
        ctx.fillRect(0, 0, width, height);

        var oldDpr = this.renderer.devicePixelRatio;
        this.renderer.devicePixelRatio = 1;
        this.renderer.setSize(width, height, false);
        this.renderer.enableScissorTest(false);
        this.renderer.setViewport(0, 0, width, height);
        this.renderer.setClearColor(0x08090c, 1);
        this.renderer.clear(true, true, true);

        var sx = width / oldW;
        var sy = height / oldH;
        var panelRects = [];

        for (var i = 0; i < this.panels.length; i++) {
            var panel = this.panels[i];
            if (this.maximizedIdx !== null && this.maximizedIdx !== i) continue;
            var r = panel.el.getBoundingClientRect();
            if (r.width < 2 || r.height < 2) continue;

            var surf = this.surfaces[panel.subject];
            var scene = this.scenes[panel.subject];
            if (
                !surf ||
                !scene ||
                surf.loaded.state() !== "resolved" ||
                !panel.active ||
                panel.active.loaded.state() !== "resolved"
            ) {
                continue;
            }

            var vpLeft = Math.floor((r.left - stageRect.left) * sx);
            var vpTop = Math.floor((r.top - stageRect.top) * sy);
            var vpW = Math.max(1, Math.floor(r.width * sx));
            var vpH = Math.max(1, Math.floor(r.height * sy));
            var vpBottom = height - (vpTop + vpH);

            this._prepareSceneCamera(scene, vpW / vpH, panel);
            this.applyPanelToSurface(panel, vpW, vpH);
            if (surf.prerender) {
                surf.prerender(this.renderer, scene, this.camera);
            }

            this.renderer.resetGLState();
            this.renderer.setViewport(vpLeft, vpBottom, vpW, vpH);
            this.renderer.setScissor(vpLeft, vpBottom, vpW, vpH);
            this.renderer.enableScissorTest(true);
            this.renderer.clear(false, true, false);
            this.renderer.render(scene, this.camera);

            panelRects.push({
                panel: panel,
                x: vpLeft,
                y: vpTop,
                w: vpW,
                h: vpH,
            });
        }

        ctx.drawImage(this.canvasEl, 0, 0, width, height);

        // Draw crisp panel borders, headers, and picked readouts on 2D overlay.
        ctx.font = "12px sans-serif";
        for (var k = 0; k < panelRects.length; k++) {
            var pr = panelRects[k];
            ctx.strokeStyle = pr.panel.isReference ? "#3b82f6" : "#262b33";
            ctx.lineWidth = 1;
            ctx.strokeRect(pr.x + 0.5, pr.y + 0.5, pr.w - 1, pr.h - 1);

            var labelTxt = (pr.panel.isReference ? "[REF] " : "") + pr.panel.label;
            var labelW = Math.min(
                pr.w - 12,
                Math.max(80, Math.ceil(ctx.measureText(labelTxt).width) + 16)
            );
            ctx.fillStyle = "rgba(13, 15, 18, 0.72)";
            ctx.fillRect(pr.x + 6, pr.y + 6, labelW, 20);
            ctx.fillStyle = "#f1f5f9";
            ctx.fillText(labelTxt, pr.x + 12, pr.y + 20);

            if (pr.panel.marker) {
                var txt = pr.panel.pickedEl.textContent;
                var pickW = Math.min(
                    pr.w - 12,
                    Math.max(80, Math.ceil(ctx.measureText(txt).width) + 16)
                );
                ctx.fillStyle = "rgba(13, 15, 18, 0.8)";
                ctx.fillRect(pr.x + 6, pr.y + pr.h - 26, pickW, 20);
                ctx.fillStyle = pr.panel.marker.isSource ? "#22d3ee" : "#f8fafc";
                ctx.fillText(txt, pr.x + 12, pr.y + pr.h - 12);
            }
        }

        this.renderer.enableScissorTest(false);
        this.renderer.devicePixelRatio = oldDpr;
        this.renderer.setSize(oldW, oldH, false);
        this.draw();
        return outCanvas.toDataURL("image/png");
    };

    MultiViewer.prototype.saveIMG = function (width, height, post) {
        var dataUrl = this.getImageDataURL(width, height);
        if (post !== undefined) {
            $.post(post, { png: dataUrl });
        } else {
            var a = document.createElement("a");
            a.download = "pycortex_multiview.png";
            a.href = dataUrl;
            a.click();
        }
    };

    MultiViewer.prototype.capturePNG = function (width, height, post) {
        var self = this;
        setTimeout(function () {
            self.saveIMG(width, height, post);
        }, 0);
        return true;
    };

    module.MultiViewer = MultiViewer;

    return module;
})(multiview || {});
