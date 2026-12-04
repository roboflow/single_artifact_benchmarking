// Time one synchronous batch-one prediction at a time on a prepared feature provider.
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <time.h>

static MLFeatureValue *feature(NSDictionary *spec, NSError **error) {
    NSData *data = spec[@"data"];
    NSArray<NSNumber *> *shape = spec[@"shape"];
    NSString *type = spec[@"dtype"];
    if ([type isEqual:@"rgb"]) {
        if (shape.count != 3 || [shape[2] integerValue] != 3) return nil;
        size_t height = [shape[0] unsignedIntegerValue], width = [shape[1] unsignedIntegerValue];
        if (!height || !width || data.length / height / width != 3 || data.length != height * width * 3) return nil;
        CVPixelBufferRef pixels = NULL;
        if (CVPixelBufferCreate(NULL, width, height, kCVPixelFormatType_32BGRA, NULL, &pixels) != kCVReturnSuccess)
            return nil;
        if (CVPixelBufferLockBaseAddress(pixels, 0) != kCVReturnSuccess) {
            CVPixelBufferRelease(pixels);
            return nil;
        }
        uint8_t *base = CVPixelBufferGetBaseAddress(pixels);
        for (size_t y = 0; y < height; y++) {
            uint8_t *dst = base + y * CVPixelBufferGetBytesPerRow(pixels);
            const uint8_t *src = (const uint8_t *)data.bytes + y * width * 3;
            for (size_t x = 0; x < width; x++) {
                dst[4*x] = src[3*x+2];
                dst[4*x+1] = src[3*x+1];
                dst[4*x+2] = src[3*x];
                dst[4*x+3] = 255;
            }
        }
        CVPixelBufferUnlockBaseAddress(pixels, 0);
        MLFeatureValue *value = [MLFeatureValue featureValueWithPixelBuffer:pixels];
        CVPixelBufferRelease(pixels);
        return value;
    }
    NSDictionary *types = @{@"float32": @(MLMultiArrayDataTypeFloat32), @"float64": @(MLMultiArrayDataTypeDouble),
                            @"int32": @(MLMultiArrayDataTypeInt32)};
    NSNumber *number = types[type];
    if (!number) return nil;
    MLMultiArray *array = [[MLMultiArray alloc] initWithShape:shape dataType:number.integerValue error:error];
    if (!array || data.length != array.count * ([type isEqual:@"float64"] ? 8 : 4)) return nil;
    memcpy(array.dataPointer, data.bytes, data.length);
    return [MLFeatureValue featureValueWithMultiArray:array];
}

static BOOL benchmark(NSString *path, NSDictionary *inputs, NSInteger warmups, NSInteger count,
                      double *ms, NSError **error) {
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    MLModel *model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:config error:error];
    if (!model) return NO;
    NSMutableDictionary *values = [NSMutableDictionary dictionary];
    for (NSString *name in inputs) {
        MLFeatureValue *value = feature(inputs[name], error);
        if (!value) {
            if (!*error) *error = [NSError errorWithDomain:@"SAB" code:1 userInfo:@{
                NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Could not prepare input %@", name]}];
            return NO;
        }
        values[name] = value;
    }
    MLDictionaryFeatureProvider *feed = [[MLDictionaryFeatureProvider alloc] initWithDictionary:values error:error];
    if (!feed) return NO;
    for (NSInteger i = -warmups; i < count; ++i) {
        NSError *predictionError = nil;
        BOOL succeeded;
        @autoreleasepool {
            uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            id<MLFeatureProvider> output = [model predictionFromFeatures:feed error:&predictionError];
            uint64_t elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
            succeeded = output != nil;
            if (i >= 0) ms[i] = elapsed / 1e6;
        }
        if (!succeeded) { *error = predictionError; return NO; }
    }
    return YES;
}

// ctypes invokes this on the benchmark thread and releases the Python GIL.
int sab_measure_serial(const char *path, const void *bytes, size_t length, int warmups, int count,
                       double *ms, char *message, size_t capacity) {
    @autoreleasepool {
        NSError *error = nil;
        NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:length freeWhenDone:NO];
        NSDictionary *inputs = [NSPropertyListSerialization propertyListWithData:data options:NSPropertyListImmutable
                                                                          format:NULL error:&error];
        if (inputs && benchmark([NSString stringWithUTF8String:path], inputs, warmups, count, ms, &error)) return 0;
        snprintf(message, capacity, "%s", error.localizedDescription.UTF8String ?: "Invalid Core ML input");
        return 1;
    }
}
